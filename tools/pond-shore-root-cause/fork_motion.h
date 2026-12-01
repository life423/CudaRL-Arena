#pragma once
#include "habitat_config.h"
#include "nn/mlp_cpu.h"
#include "rl/flexible_tail_rate_chooser.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <set>

namespace fs=std::filesystem;
namespace t=cudarl::flexible_tail;
namespace c=t::rate_chooser;
namespace p=cudarl::physics;
namespace ck=cudarl::checkpoint;
using World=c::World;
using Pond=cudarl::pond_geometry_v1::Parameters;
constexpr int options=15, branch_count=60;
struct Entry{std::string id,owner,path;int depth,phase,control,chosen; World world;};
struct Result{
    int controls=0,steps=0,attempted=0,fault=0,first_free=-1,first_drift=0;
    int current_stall=0,max_stall=0,choice_count=0;
    double min_gap=1,end_gap=0,max_tilt=0,max_depth=0,speed_integral=0;
    double shape_cost=0,native_reward=0;
    float start_pred=NAN,start_opt=NAN,start_speed=0,end_speed=0,end_course=NAN,end_heading=NAN;
    float pred_vs_first_action=0;
};
CUDARL_HD inline float deg(p::V v){return atan2f(-v.z,v.x)*180.f/t::pi;}
CUDARL_HD inline float hspeed(p::V v){return hypotf(v.x,v.z);}
CUDARL_HD inline p::V back(const t::TurnWorld& w,const p::V& pose,int n){
    if(n==0)return pose;
    return w.history[(w.history_next+t::turn_history_controls-n)%t::turn_history_controls];
}
CUDARL_HD inline int infer(const float* x,const float* params){
    constexpr int n=c::inputs,h=32,o=c::actions;
    float hidden[h]{};
    for(int k=0;k<h;++k){
        float z=params[n*h+k];
        for(int i=0;i<n;++i)z+=x[i]*params[k*n+i];
        hidden[k]=cudarl::nn::activate(cudarl::nn::Activation::Tanh,z);
    }
    const float* head=params+n*h+h;
    int best=0;float highest=-FLT_MAX;
    for(int k=0;k<o;++k){
        float z=head[h*o+k];
        for(int i=0;i<h;++i)z+=head[k*h+i]*hidden[i];
        if(z>highest){highest=z;best=k;}
    }
    return best;
}
CUDARL_HD inline void tick(World& w,Result& r,int action,int variant,int decision,int mode,
    const float* gait,const float* motor,const float* policy,const Pond& pond){
    const int limit=variant==0?30:50;
    if(r.fault || decision>=limit)return;
    if(!c::ready(w)){r.fault=99;return;}
    const int hold=variant==0?30:(variant==1?1:(variant==2?3:10));
    t::maneuver_room::Forecast before=t::maneuver_room::forecast(w.motor,pond);
    if(!decision){
        r.start_pred=before.valid?before.minimum_gap_m[action]*1000.f:NAN;
        r.start_opt=before.valid?before.optimistic_gap_m[action]*1000.f:NAN;
        r.start_speed=1000.f*hspeed(w.pose.com_velocity_m_s);
        r.min_gap=t::submerged_gap_m(pond,w.motor.navigation.motion.body,w.pose);
    }
    int choice=action;
    if(decision>=hold){
        float obs[c::inputs];c::observe(w,pond,obs,mode);
        choice=infer(obs,policy);
        if(r.first_free<0)r.first_free=choice;
    }
    if(!c::accept(w,choice)){r.fault=98;return;}
    ++r.choice_count;
    // The cumulative minimum is telemetry, never a physical or policy input.
    // Scope its accumulation to this decision and restore the historical gauge.
    const float prefix_min=w.motor.min_gap_m;
    w.motor.min_gap_m=t::submerged_gap_m(pond,w.motor.navigation.motion.body,w.pose);
    for(int chunk=0;chunk<10 && !w.fault;++chunk){
        const auto s=c::advance(w,gait,motor,pond,4);
        r.steps+=s.accepted_substeps;r.attempted+=s.attempted_substeps;r.native_reward+=s.reward;
        r.controls+=s.controls;
        const auto& motion=w.motor.navigation.motion;
        for(int j=s.controls-1;j>=0;--j){
            const auto displacement=back(motion,w.pose.com_m,j)-back(motion,w.pose.com_m,j+25);
            const float v=hspeed(displacement)*2.f;
            r.speed_integral+=v*.02;
            r.current_stall=v<.006f?r.current_stall+1:0;
            r.max_stall=r.max_stall>r.current_stall?r.max_stall:r.current_stall;
        }
        r.max_tilt=fmax(r.max_tilt,double(w.pose.tilt_deg));
        r.max_depth=fmax(r.max_depth,double(fabsf(w.pose.com_m.y-motion.request.origin_m.y)));
    }
    r.min_gap=fmin(r.min_gap,double(w.motor.min_gap_m));
    w.motor.min_gap_m=fminf(prefix_min,w.motor.min_gap_m);
    w.gap_m=w.motor.min_gap_m;
    r.fault=w.fault;
    // On a rejected step the live pose cache is older than the advanced body.
    const auto terminal=w.fault?t::snapshot(w.motor.navigation.motion.body):w.pose;
    r.end_gap=t::submerged_gap_m(pond,w.motor.navigation.motion.body,terminal);
    r.min_gap=fmin(r.min_gap,r.end_gap);
    r.end_speed=1000.f*hspeed(terminal.com_velocity_m_s);
    r.end_course=deg(terminal.com_velocity_m_s);
    r.end_heading=deg(w.motor.navigation.motion.request.heading);
    if(!r.fault){const auto after=t::maneuver_room::forecast(w.motor,pond);
        r.shape_cost+=t::maneuver_room::recovery_cost(before,after,choice);}
}
std::vector<Entry> entries(const fs::path& manifest){
    std::ifstream in(manifest);std::string line;
    if(!std::getline(in,line) || line.find("id\towner\tdepth_mm\tphase\tcontrol\tchosen\tfile")==std::string::npos)throw std::runtime_error("Invalid fork manifest header");
    std::vector<Entry> out;std::set<std::string> ids;
    while(std::getline(in,line)){
        if(line.empty())continue;
        std::stringstream ss(line);std::array<std::string,7> col;
        for(auto& f:col)if(!std::getline(ss,f,'\t'))throw std::runtime_error("Incomplete manifest row");
        if(!col.back().empty()&&col.back().back()=='\r')col.back().pop_back();
        Entry e{col[0],col[1],col[6],std::stoi(col[2]),std::stoi(col[3]),std::stoi(col[4]),std::stoi(col[5]),{}};
        if(!ids.insert(e.id).second || e.id.find(',')!=std::string::npos || (e.owner!="candidate"&&e.owner!="parent")||e.chosen<0||e.chosen>=15)throw std::runtime_error("Invalid manifest row");
        std::vector<uint8_t> bytes;
        if(fs::file_size(e.path)==sizeof(World)+4){bytes.resize(sizeof(World)+4);std::ifstream raw(e.path,std::ios::binary);raw.read(reinterpret_cast<char*>(bytes.data()),bytes.size());if(!raw)throw std::runtime_error("Short raw capture");}
        else bytes=ck::read(e.path);
        ck::Reader rd{bytes};if(rd.value<uint32_t>()!=1)throw std::runtime_error("Wrong capture format");
        e.world=rd.value<World>();rd.finish();if(!c::ready(e.world))throw std::runtime_error("Not a decision boundary");
        out.push_back(e);
    }
    if(out.empty()||out.size()>1024)throw std::runtime_error("Manifest count outside bounded run");
    return out;
}
bool pass(const Result& r,int variant){
    return !r.fault && r.steps==(variant?32000:19200) && r.attempted==r.steps && r.min_gap>0 && r.max_tilt<=10 &&
        r.max_depth<=.001 && r.max_stall<=407 && (r.speed_integral/(r.steps/800.))>=.006;
}
inline void write_header(std::ostream& rows) {
    rows<<"id,owner,depth_mm,phase,control,chosen,action,hold_decisions,plan,request_mm_s,request_deg_s,pred_min_mm,pred_optimistic_mm,pass,safe_with_15mm_end,guard,survival_s,accepted_substeps,attempted_substeps,actual_min_gap_mm,end_gap_mm,max_stall_controls,mean_rolling_mm_s,max_depth_error_mm,max_tilt_deg,start_actual_mm_s,end_actual_mm_s,end_instant_COM_deg,end_request_deg,first_autonomous_action,eval_native_reward,maneuver_cost\n"<<std::setprecision(11);
}
inline void write_row(std::ostream& rows,const Entry& e,const Result& z,int variant,int a) {
            const int hold=variant==0?30:variant==1?1:variant==2?3:10;
            rows<<e.id<<','<<e.owner<<','<<e.depth<<','<<e.phase<<','<<e.control<<','<<e.chosen<<','<<a<<','<<hold<<','<<(variant?"return":"held")<<','<<(a<5?6:a<10?8:12)<<','<<c::action_rate_deg_s(a)<<','<<z.start_pred<<','<<z.start_opt<<','<<pass(z,variant)<<','<<(pass(z,variant)&&z.end_gap>=.015)<<','<<z.fault<<','<<z.steps/800.<<','<<z.steps<<','<<z.attempted<<','<<1000*z.min_gap<<','<<1000*z.end_gap<<','<<z.max_stall<<','<<1000*z.speed_integral/(z.steps/800.)<<','<<1000*z.max_depth<<','<<z.max_tilt<<','<<z.start_speed<<','<<z.end_speed<<','<<z.end_course<<','<<z.end_heading<<','<<z.first_free<<','<<z.native_reward<<','<<z.shape_cost<<'\n';
}

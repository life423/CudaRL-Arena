#include "habitat_config.h"
#include "rl/flexible_tail_rate_chooser.h"
#include "nn/mlp_cpu.h"
#include "../pond-flexible-tail-chooser/region_credit.h"
#include <array>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
namespace t=cudarl::flexible_tail;
namespace rc=t::rate_chooser;
namespace ck=cudarl::checkpoint;
using Actor=cudarl::nn::CpuMlp<float>;

struct Reward {float base=0,regional=0,room_cost=0;float total()const{return base+regional-room_cost;}};
static void motion(std::ostream& out,const rc::World& w){
    const auto& body=w.motor.navigation.motion.body;
    const auto current=t::fast::feedback_sample(w.motor),previous=t::fast::feedback_sample(w.motor,25);
    const auto pose=w.fault?t::snapshot(body):w.pose;
    const double speed=std::hypot(current.velocity_m_s.x,current.velocity_m_s.z);
    const auto bearing=[](cudarl::physics::V v){return std::atan2(-v.z,v.x)*180./t::pi;};
    const double invalid=std::numeric_limits<double>::quiet_NaN();
    // Differentiating the course across a rejected substep mixes two time bases.
    const bool reliable=!w.fault && current.reliable && previous.reliable;
    const double rate=reliable?t::yaw_offset_error(previous.velocity_m_s,current.velocity_m_s)/.5:invalid;
    out<<','<<w.fault<<','<<w.config.target_speed_m_s*1000.<<','<<w.config.desired_course_rate_rad_s*180./t::pi
       <<','<<std::hypot(pose.com_velocity_m_s.x,pose.com_velocity_m_s.z)*1000.
       <<','<<(!w.fault&&current.reliable?speed*1000.:invalid)
       <<','<<bearing(w.motor.navigation.motion.request.heading)<<','<<bearing(body.orientation.rotate({1,0,0}))
       <<','<<bearing(pose.com_velocity_m_s)<<','<<(!w.fault&&current.reliable?bearing(current.velocity_m_s):invalid)
       <<','<<body.velocity[4]*180./t::pi<<','<<rate*180./t::pi<<','<<(reliable?rate/speed:invalid)
       <<','<<(reliable&&std::abs(rate)>1e-8?1000.*speed/std::abs(rate):invalid)
       <<','<<1000.*t::submerged_gap_m(larger_pond,body,pose);
}
Reward step(rc::World& w,int action,const float* gait,const float* motor){
    const auto before=t::maneuver_room::forecast(w.motor,larger_pond);
    const int visits=w.visits;
    if(!rc::accept(w,action))throw std::runtime_error("Invalid intervention");
    const auto s=rc::advance(w,gait,motor,larger_pond,rc::decision_controls);
    if(s.fault!=0 && s.fault!=rc::Clearance)throw std::runtime_error("Unexpected physical failure");
    Reward r;r.base=s.reward;
    if(!s.fault){
        r.regional=t::regional::reward_per_region*t::regional::new_regions(w,visits);
        r.room_cost=t::maneuver_room::recovery_cost(before,t::maneuver_room::forecast(w.motor,larger_pond),action);
    }
    return r;
}
int main(int argc,char** argv){
    try{
        if(argc!=8)throw std::runtime_error("Usage: reward_audit states.tsv gait motor parent candidate new-rewards.csv new-motion.csv");
        const auto gait=t::read_navigation_weights(argv[2],t::NavigationMode::Gait);
        const auto model=t::steering::read_model(argv[3]);
        auto motor=model.weights;motor.insert(motor.end(),model.frozen_skip.begin(),model.frozen_skip.end());
        int pm,cm;Actor parent(rc::actor_spec()),candidate(rc::actor_spec());
        parent.params()=rc::read_weights(argv[4],&pm);candidate.params()=rc::read_weights(argv[5],&cm);
        if(pm!=2||cm!=4)throw std::runtime_error("Unexpected chooser");
        std::ifstream input(argv[1]);std::ofstream out,telemetry;std::string line;
        if(!std::getline(input,line)||std::filesystem::exists(argv[6])||std::filesystem::exists(argv[7]))throw std::runtime_error("Missing manifest or reused output");
        out.exceptions(std::ios::badbit|std::ios::failbit);out.open(argv[6]);
        telemetry.exceptions(std::ios::badbit|std::ios::failbit);telemetry.open(argv[7]);
        telemetry<<std::setprecision(10)<<"id,action,stage,fault,request_mm_s,request_deg_s,instant_mm_s,feedback_mm_s,request_heading_deg,body_heading_deg,instant_COM_course_deg,feedback_COM_course_deg,body_yaw_deg_s,course_rate_deg_s,curvature_rad_m,radius_mm,native_gap_mm\n";
        out<<std::setprecision(10)<<"id,owner,depth_mm,phase,control,chosen,action,immediate_base,immediate_region,immediate_room_cost,immediate_total,decisions_budget,accepted_substeps,fault,discounted_return\n";
        while(std::getline(input,line)){
            if(!line.empty()&&line.back()=='\r')line.pop_back();
            std::istringstream row(line);std::array<std::string,7> f;
            for(auto& v:f)if(!std::getline(row,v,'\t'))throw std::runtime_error("Invalid manifest");
            const auto bytes=ck::read(f[6]);ck::Reader rd{bytes};
            if(rd.value<uint32_t>()!=1)throw std::runtime_error("Invalid snapshot");
            const auto original=rd.value<rc::World>();rd.finish();
            const bool inherited=f[1]=="parent";auto& policy=inherited?parent:candidate;
            const int budget=f[0].find("-80-p")!=std::string::npos && f[4]=="160"?50:1;
            telemetry<<f[0]<<",-1,before";motion(telemetry,original);telemetry<<'\n';
            for(int a=0;a<15;++a){
                auto w=original;
                const auto first=step(w,a,gait.data(),motor.data());
                telemetry<<f[0]<<','<<a<<",after_pulse";motion(telemetry,w);telemetry<<'\n';
                double sum=first.total(),weight=1.;
                for(int i=1;i<budget&&!w.fault;++i){
                    float obs[rc::inputs];rc::observe(w,larger_pond,obs,inherited?pm:cm);policy.forward(obs,1);
                    const auto logits=policy.output();const int action=int(std::max_element(logits,logits+15)-logits);
                    weight*=.994f;sum+=weight*step(w,action,gait.data(),motor.data()).total();
                }
                out<<f[0]<<','<<f[1]<<','<<f[2]<<','<<f[3]<<','<<f[4]<<','<<f[5]<<','<<a<<','
                   <<first.base<<','<<first.regional<<','<<first.room_cost<<','<<first.total()<<','<<budget<<','
                   <<(w.accepted_substeps-original.accepted_substeps)<<','<<w.fault<<','<<sum<<'\n';
            }
        }
    }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}

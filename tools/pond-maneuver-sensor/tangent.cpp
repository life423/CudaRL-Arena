#include "rl/flexible_tail_rate_chooser.h"
#include "rl/flexible_tail_maneuver_room.h"
#include "habitat_config.h"
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
namespace fs=std::filesystem;
namespace tail=cudarl::flexible_tail;
namespace chooser=tail::rate_chooser;
namespace room=tail::maneuver_room;
namespace physics=cudarl::physics;
using Clock=std::chrono::steady_clock;

int run(int argc,char**argv) {
    const bool new_holdout=argc==4&&std::string(argv[3])=="--oblique-holdout";
    if(argc<3||argc>4||(argc==4&&std::string(argv[3])!="--equal-clearance"&&!new_holdout))throw std::runtime_error("Usage: maneuver_tangent_check LIVE_DATA NEW_OUT [--equal-clearance|--oblique-holdout]");
    const auto deadline=Clock::now()+std::chrono::seconds(20);
    const fs::path data=argv[1],out=argv[2];
    if(!fs::create_directory(out))throw std::runtime_error("Tangent output already used");
    const auto gait=tail::read_navigation_weights((data/"fitted-gait.bin").string(),tail::NavigationMode::Gait);
    const auto motor=tail::steering::read_model((data/"exploration-motor-88.bin").string());
    const auto starts=tail::read_navigation_worlds((data/"straight-evaluation-starts.bin").string());
    auto packed=motor.weights;packed.insert(packed.end(),motor.frozen_skip.begin(),motor.frozen_skip.end());
    tail::steering::Config config;config.study=tail::steering::Study::Rate;config.material=motor.material;
    std::ofstream csv(out/"tangent.csv");
    std::ofstream intervals(out/"charged-decisions.csv");
    intervals<<"depth_mm,direction,action,decision_start_s,decision_end_s,nominal_cost,confident_cost,predicted_gap_mm,optimistic_gap_mm\n";
    csv<<"depth_mm,direction,macro,initial_rate_deg_s,action,predicted_gap_mm,true_gap_mm,censored_stop,decision_cost,zero_cost_safe_decisions,positive_cost_decisions,first_speed_mm_s,old_cost,old_charged_decisions\n";
    int attempted=0,pairs=0,unavailable=0,safe=0,safe_recognized=0,stops=0,stops_recognized=0,prefix_failures=0;
    double initial_curvature_sum=0;
    auto step=[&](chooser::World& w) {
        if(Clock::now()>=deadline||attempted>=364800)throw std::runtime_error("Tangent budget reached");
        const auto r=chooser::advance(w,gait.data(),packed.data(),larger_pond,4);
        attempted+=r.attempted_substeps;
        if(r.fault&&r.fault!=chooser::Clearance)throw std::runtime_error("Unexpected native fault");
        return r;
    };
    for(int depth:{72,75,80})for(int sign:{-1,1}) {
        auto source=starts.at(sign<0?8:9);
        const float dy=-.001f*depth-source.legs[source.active_leg].goal_m.y;
        source.motion.body.position.y+=dy/physics::scale;
        for(auto& p:source.motion.history)p.y+=dy;
        for(int i=0;i<source.leg_count;i++)source.legs[i].goal_m.y+=dy;
        tail::prepare_navigation(source);
        const auto b=tail::snapshot(source.motion.body);
        const auto travel=tail::turn_course(source.motion,b.com_m,50);
        const float az=new_holdout ? .65f:0.f;
        physics::V tangent{-float(larger_pond.water_radius_x_m)*sinf(az),0,float(larger_pond.water_radius_z_m)*cosf(az)};
        tangent=tangent*(sign/physics::norm(tangent));
        const float yaw=atan2f(physics::cross(travel,tangent).y,physics::dot(travel,tangent));
        // Using the same world position across depths can place deeper bodies
        // outside clear water. In matched mode only the spawn is translated.
        auto place=[&](float x,chooser::World& state){physics::V radial{x*cosf(az),0,x*float(larger_pond.water_radius_z_m/larger_pond.water_radius_x_m)*sinf(az)};
            chooser::initialize(state,source,radial-tangent*.046f,yaw,motor.kind,config);};
        float x=.608f;
        if(argc==4) {
            float wet=.4f,dry=.76f;
            for(int n=0;n<20;++n) {
                const float midpoint=(wet+dry)*.5f;chooser::World probe{};place(midpoint,probe);
                const auto gap=tail::submerged_gap_m(larger_pond,probe.motor.navigation.motion.body,probe.pose);
                if(gap>=.010)wet=midpoint;else dry=midpoint;
            }
            x=wet;
        }
        chooser::World prefix{};place(x,prefix);
        // At the east bank +Z travel requires negative yaw for an inward arc.
        const int inside=7-sign,straight=7;
        const int warm_chunks=new_holdout?70:50;
        for(int i=0;i<warm_chunks&&!prefix.fault;i++) {
            if(chooser::ready(prefix)&&!chooser::accept(prefix,inside))throw std::runtime_error("Warmup refused");
            step(prefix);
        }
        if(prefix.fault||!chooser::ready(prefix)) {
            csv<<depth<<','<<sign<<",prefix,"<<prefix.motor.navigation.motion.controls<<",,,,,"<<prefix.fault<<",,,,\n";
            ++prefix_failures;continue;
        }
        const auto now=tail::fast::feedback_sample(prefix.motor),prev=tail::fast::feedback_sample(prefix.motor,25);
        const float rate=tail::yaw_offset_error(prev.velocity_m_s,now.velocity_m_s)*2.f*180.f/tail::pi;
        const float entry_speed=1000.f*physics::norm(now.velocity_m_s);
        for(int action:{inside,straight,7+sign}) {
            auto w=prefix;
            auto before=room::forecast(w.motor,larger_pond);
            if(!before.valid)throw std::runtime_error("Missing warm turn history");
            const float predicted=before.minimum_gap_m[action];
            float actual=FLT_MAX,cost=0,old_cost=0;int allowed=0,charged=0,old_charged=0;
            for(int macro=0;macro<30&&!w.fault;++macro) {
                if(!chooser::ready(w)||!chooser::accept(w,action))throw std::runtime_error("Tangent request refused");
                for(int chunk=0;chunk<10&&!w.fault;++chunk) {
                    step(w);
                    if (!w.fault) actual=fminf(actual,float(tail::submerged_gap_m(larger_pond,w.motor.navigation.motion.body,w.pose)));
                }
                const auto next=room::forecast(w.motor,larger_pond);
                const float decision=room::recovery_cost(before,next,action);
                float nominal=0.f;
                if(before.valid&&next.valid&&next.minimum_gap_m[action]<=0.f) {
                    int lost=0;for(int i=0;i<15;++i)lost+=(before.minimum_gap_m[i]>0.f)-(next.minimum_gap_m[i]>0.f);
                    if(lost>0){nominal=.08f*lost/15.f;old_cost+=nominal;++old_charged;}
                }
                if(nominal>0.f||decision>0.f)intervals<<depth<<','<<sign<<','<<action<<','<<macro*.8f<<','<<(macro+1)*.8f<<','<<nominal<<','<<decision<<','<<1000*next.minimum_gap_m[action]<<','<<1000*next.optimistic_gap_m[action]<<'\n';
                cost+=decision;
                if(before.valid&&next.valid&&next.minimum_gap_m[action]>0.f){if(decision!=0.f)throw std::runtime_error("Charged predicted safe path");++allowed;}
                if(decision>0.f)++charged;
                if(!next.valid&&!w.fault)++unavailable;
                before=next;
            }
            if(w.fault){++stops;stops_recognized+=predicted<=0.f;}
            else {++safe;safe_recognized+=predicted>0.f;}
            csv<<std::setprecision(9)<<depth<<','<<sign<<','<<warm_chunks<<','<<rate<<','<<action<<','<<1000*predicted<<',';
            if(!w.fault)csv<<1000*actual;
            csv<<','<<w.fault<<','<<cost<<','<<allowed<<','<<charged<<','<<entry_speed<<','<<old_cost<<','<<old_charged<<'\n';
            initial_curvature_sum+=fabs(rate);++pairs;
        }
    }
    const bool passed=pairs==18&&prefix_failures==0&&safe>0&&stops>0&&safe_recognized>=.75*safe&&stops_recognized>=.75*stops;
    std::ofstream report(out/"summary.json");report<<std::boolalpha<<"{\"pass\":"<<passed<<",\"pairs\":"<<pairs<<",\"physics_substeps\":"<<attempted<<",\"actual_clear\":"<<safe
        <<",\"recognized_clear\":"<<safe_recognized<<",\"actual_stop\":"<<stops<<",\"recognized_stop\":"<<stops_recognized
        <<",\"mean_abs_incoming_rate_deg_s\":"<<initial_curvature_sum/(pairs?pairs:1)<<",\"prefix_failures\":"<<prefix_failures<<",\"temporary_unavailable_decisions\":"<<unavailable<<",\"optimizer_updates\":0}\n";
    std::cout<<pairs<<" tangent cases, clear "<<safe_recognized<<"/"<<safe<<", stoppages "<<stops_recognized<<"/"<<stops<<", "<<attempted<<" substeps\n";
    return passed?0:2;
}
int main(int argc,char**argv){try{return run(argc,argv);}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}


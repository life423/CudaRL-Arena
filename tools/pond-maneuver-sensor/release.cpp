#include "rl/flexible_tail_rate_chooser.h"
#include "habitat_config.h"
#include <chrono>
#include <filesystem>
#include <fstream>
#include <future>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
namespace fs=std::filesystem;
namespace tail=cudarl::flexible_tail;
namespace chooser=tail::rate_chooser;
namespace physics=cudarl::physics;
using Clock=std::chrono::steady_clock;
int run(int argc,char** argv){
    if(argc!=3)throw std::runtime_error("Usage: maneuver_release_capture LIVE_DATA NEW_OUT");
    const fs::path data=argv[1],out=argv[2];
    if(!fs::create_directories(out))throw std::runtime_error("Fresh output required");
    const auto deadline=Clock::now()+std::chrono::seconds(20);
    const auto gait=tail::read_navigation_weights((data/"fitted-gait.bin").string(),tail::NavigationMode::Gait);
    const auto motor=tail::steering::read_model((data/"exploration-motor-88.bin").string());
    const auto starts=tail::read_navigation_worlds((data/"straight-evaluation-starts.bin").string());
    auto packed=motor.weights;packed.insert(packed.end(),motor.frozen_skip.begin(),motor.frozen_skip.end());
    tail::steering::Config config;config.study=tail::steering::Study::Rate;config.material=motor.material;
    std::vector<std::future<int>> workers;
    for(int speed=0;speed<3;++speed)workers.emplace_back(std::async(std::launch::async,[&,speed]{
        int steps=0;
        for(int prior:{-8,-4,4,8})for(int seconds:{4,8,12}) {
            chooser::World w{};chooser::initialize(w,starts[8],{.012f,0,-.015f},.47f,motor.kind,config);
            auto macro=[&](int a) {
                if(Clock::now()>deadline||steps>1100000)throw std::runtime_error("Open-water calibration cap reached");
                if(chooser::ready(w)&&!chooser::accept(w,a))throw std::runtime_error("Invalid release fixture");
                auto result=chooser::advance(w,gait.data(),packed.data(),larger_pond,4);
                steps+=result.attempted_substeps;
                if(w.fault)throw std::runtime_error("Open-water release stopped");
            };
            for(int c=0;c<100;++c)macro(speed*5+2); // 8 s established gait and requested speed
            for(int c=0;c<seconds*25/2;++c)macro(speed*5+(prior+8)/4);
            std::ostringstream name;name<<"speed"<<speed<<"-prior"<<prior<<"-for"<<seconds<<".csv";
            std::ofstream trace(out/name.str());trace<<std::setprecision(9)<<"t,dx,ds,speed,rate,heading_error,body_error\n";
            auto initial=tail::fast::feedback_sample(w.motor),prev=tail::fast::feedback_sample(w.motor,25);
            auto direction=initial.velocity_m_s/physics::norm(initial.velocity_m_s);
            auto side=physics::cross({0.f,1.f,0.f},direction);
            auto origin=w.pose.com_m;
            auto initial_rate=tail::yaw_offset_error(prev.velocity_m_s,initial.velocity_m_s)*2.f;
            auto held=tail::yaw_offset_error(initial.velocity_m_s,w.motor.navigation.motion.request.heading);
            auto bodyerr=tail::yaw_offset_error(initial.velocity_m_s,w.motor.navigation.motion.body.orientation.rotate({1,0,0}));
            auto emit=[&](float t){auto delta=w.pose.com_m-origin;trace<<t<<','<<physics::dot(delta,direction)<<','<<physics::dot(delta,side)<<','<<physics::norm(initial.velocity_m_s)<<','<<initial_rate<<','<<held<<','<<bodyerr<<'\n';};
            emit(0.f);
            for(int c=0;c<300;++c){macro(speed*5+2);if((c+1)%5==0)emit((c+1)*.08f);}
        }
        return steps;
    }));
    int total=0;for(auto& task:workers)total+=task.get();
    std::ofstream receipt(out/"summary.json");receipt<<"{\"fit_trajectories\":36,\"sampled_start\":8,\"physics_substeps\":"<<total<<",\"optimizer_updates\":0}\n";
    return 0;
}
int main(int argc,char**argv){try{return run(argc,argv);}catch(const std::exception& ex){std::cerr<<ex.what()<<'\n';return 1;}}


#include "habitat_config.h"
#include "core/rng.h"
#include "nn/mlp_cpu.h"
#include "rl/flexible_tail_rate_chooser.h"
#include "rl/ppo_math.h"
#ifdef CUDARL_REQUEST_DURATION
#include "request-duration.h"
#endif
#include <filesystem>
#include <fstream>
#include <future>
#include <iomanip>
#include <iostream>
#include <sstream>
namespace tail=cudarl::flexible_tail;
namespace chooser=tail::rate_chooser;
namespace fs=std::filesystem;

std::string trials(int index,const fs::path& file,const std::vector<float>& gait,const std::vector<float>& packed,
                   tail::steering::Kind kind,const std::vector<float>& weights,int mode
#ifdef CUDARL_REQUEST_DURATION
                   ,const std::vector<float>& timing
#endif
                   ) {
    const auto bytes=cudarl::checkpoint::read(file.u8string());
    cudarl::checkpoint::Reader in{bytes};
    if(in.value<uint32_t>()!=1)throw std::runtime_error("Invalid held-out world format");
    const auto source=in.value<chooser::World>();in.finish();
    if(!chooser::ready(source) || source.motor_kind!=kind)throw std::runtime_error("Wrong held-out motor or fork phase");
    cudarl::nn::CpuMlp<float> actor(chooser::actor_spec());
    actor.params()=weights;
    std::ostringstream rows;rows<<std::setprecision(10);
    for(int replicate=-1;replicate<16;++replicate){
#ifdef CUDARL_REQUEST_DURATION
        if(timing.empty() && replicate>=0)break;
        tail::request_duration::ClockState clock{};
        cudarl::nn::CpuMlp<float> head(tail::request_duration::spec(3));
        if(!timing.empty())head.params()=timing;
        std::array<int,3> issued{};int repeated=0;
#endif
        auto w=source;
#ifdef CUDARL_REQUEST_SELECTION
        std::array<int,3> room_choices{};
#endif
        int decisions=0,straight=0,releases=0,near_controls=0,longest_near=0,initial_choice=-1;
        double first_probability=0;
        while(decisions<20 && !w.fault){
            float obs[chooser::inputs],logp[chooser::actions];
            chooser::observe(w,larger_pond,obs,mode);
            actor.forward(obs,1);
            cudarl::rl::log_softmax(actor.output(),chooser::actions,logp);
            const auto u=cudarl::rng::uniform(20261126u,32*index+replicate+1,decisions);
#ifdef CUDARL_REQUEST_DURATION
            const int proposal=cudarl::rl::sample_action(logp,chooser::actions,u,true);
            int length=0;
            if(!clock.remaining){
                if(!timing.empty()){
                    float f[tail::request_duration::inputs],p[3];
                    tail::request_duration::features(obs,proposal,0,f);head.forward(f,1);
                    cudarl::rl::log_softmax(head.output(),3,p);
                    length=cudarl::rl::sample_action(p,3,u,replicate<0);
                }
                ++issued[length];
            }else ++repeated;
            const int choice=tail::request_duration::dispatch(clock,proposal,length);
#else
            const int choice=cudarl::rl::sample_action(logp,chooser::actions,u,replicate<0);
#endif
            if(!decisions){
                initial_choice=choice;
#ifdef CUDARL_REQUEST_DURATION
                first_probability=chooser::action_rate_deg_s(choice)==0?1.:0.;
#else
                for(int a=0;a<chooser::actions;++a)if(!chooser::action_rate_deg_s(a))first_probability+=std::exp(logp[a]);
#endif
            }
            const bool is_straight=chooser::action_rate_deg_s(choice)==0;
#ifdef CUDARL_REQUEST_SELECTION
            // Only count a turn exit if a nonzero turn was already requested.
            // Positive forecast is a prediction; the loop below verifies motion.
            const float gap=obs[tail::bank::CertifiedGap]*.05f;
            if(obs[27]!=0 && gap>0 && gap<=.020f && *std::max_element(obs+35,obs+65)>0){
                const float command=chooser::action_rate_deg_s(choice);
                ++room_choices[is_straight?1:command*obs[27]<0?2:0];
            }
#endif
            straight+=is_straight;releases+=is_straight && chooser::action_rate_deg_s(w.last_action)!=0;
            if(!chooser::accept(w,choice))throw std::runtime_error("Free choice rejected");
            ++decisions;
            for(int tick=0;tick<chooser::decision_controls && !w.fault;tick+=4){
                const auto step=chooser::advance(w,gait.data(),packed.data(),larger_pond,4);
                if(step.fault && step.fault!=chooser::Clearance)throw std::runtime_error("Invalid native trial");
                if(!step.fault && step.controls!=4)throw std::runtime_error("Partial physical decision");
                const auto gap=tail::shoreline_clearance_m(larger_pond,w.motor.navigation.motion.body,w.pose);
                const float speed=cudarl::physics::norm(tail::turn_course(w.motor.navigation.motion,w.pose.com_m,
                    tail::steering_history_controls))/(tail::steering_history_controls*tail::motor_control_s);
                near_controls=(!step.fault && gap>0 && gap<=tail::near_shore_m && speed>=.006f)?near_controls+step.controls:0;
                longest_near=std::max(longest_near,near_controls);
            }
        }
        rows<<index<<','<<replicate<<','<<initial_choice<<','<<first_probability<<','<<decisions<<','<<straight<<','
            <<releases<<','<<longest_near*tail::motor_control_s<<','<<w.fault
#ifdef CUDARL_REQUEST_SELECTION
            <<','<<room_choices[0]<<','<<room_choices[1]<<','<<room_choices[2]
#endif
#ifdef CUDARL_REQUEST_DURATION
            <<','<<issued[0]<<','<<issued[1]<<','<<issued[2]<<','<<repeated
#endif
            <<'\n';
    }
    return rows.str();
}
int main(int argc,char** argv){try{
    if(argc!=11 || fs::exists(argv[4]))throw std::runtime_error("Expected gait, motor, actor, fresh output and six held-out states");
    const auto gait=tail::read_navigation_weights(argv[1],tail::NavigationMode::Gait);
    const auto motor=tail::steering::read_model(argv[2]);
    auto packed=motor.weights;packed.insert(packed.end(),motor.frozen_skip.begin(),motor.frozen_skip.end());
    fs::path selector=fs::u8path(argv[3]);
#ifdef CUDARL_REQUEST_DURATION
    std::vector<float> timing;
    if(selector.extension()==".duration"){
        selector=selector.parent_path()/"actor.bin";
        timing=tail::request_duration::load(argv[3],cudarl::checkpoint::checksum(cudarl::checkpoint::read(selector.u8string())));
    }
#endif
    int mode=0;const auto weights=chooser::read_weights(selector.u8string(),&mode);
    std::ofstream out(argv[4]);out.exceptions(std::ios::failbit|std::ios::badbit);
    out<<"state,replicate,first_action,p_straight,decisions,straight,releases,longest_moving_near_s,fault"
#ifdef CUDARL_REQUEST_SELECTION
        <<",continued_with_room,straightened_with_room,reversed_with_room"
#endif
#ifdef CUDARL_REQUEST_DURATION
        <<",issued_0p8,issued_1p6,issued_3p2,committed_slots"
#endif
        <<'\n';
    std::vector<std::future<std::string>> jobs;
    for(int i=0;i<6;++i)jobs.push_back(std::async(std::launch::async,[&,i]{return trials(i,argv[5+i],gait,packed,motor.kind,weights,mode
#ifdef CUDARL_REQUEST_DURATION
        ,timing
#endif
        );}));
    for(auto& job:jobs)out<<job.get();
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 2;}}

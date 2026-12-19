#include "habitat_config.h"
#include "rl/flexible_tail_rate_chooser.h"
#include "region_credit.h"
#include "core/rng.h"
#include "nn/mlp_cpu.h"
#include "rl/ppo_math.h"
#include <filesystem>
#include <fstream>
#include <future>
#include <iomanip>
#include <iostream>
#include <sstream>

namespace tail=cudarl::flexible_tail;
namespace chooser=tail::rate_chooser;
namespace phys=cudarl::physics;
namespace cp=cudarl::checkpoint;
namespace fs=std::filesystem;
using Net=cudarl::nn::CpuMlp<float>;
using V=phys::V;
constexpr float discount=.994f;
struct Snapshot {chooser::World w;int origin,limit;bool tangent;};
double clearance(const chooser::World& w){return tail::shoreline_clearance_m(larger_pond,w.motor.navigation.motion.body,w.pose);}
V rolling(const chooser::World& w){
    return tail::chooser::horizontal(tail::turn_course(w.motor.navigation.motion,w.pose.com_m,
        tail::steering_history_controls))/(tail::steering_history_controls*tail::motor_control_s);
}
float shore_credit(V from,V to,float dt){
    const auto bed=cudarl::pond_geometry_v1::sample(larger_pond,.5*(from.x+to.x),.5*(from.z+to.z));
    const auto d=to-from;const float slope=hypotf(float(bed.normal.x),float(bed.normal.z)),dist=hypotf(d.x,d.z);
    if(!bed.valid||slope<=.0001f||dist<.006f*dt)return 0;
    const float along=fabsf((d.x*float(bed.normal.z)-d.z*float(bed.normal.x))/slope);
    return .16f*dt*phys::clamp((along/dist-.85f)/.15f,0.f,1.f)*fminf(1.f,along/(.008f*dt));
}
void branch(std::ostream& out,const Snapshot& start,int slot,int lane,int factual,int rep,int kind,
    Net& actor,Net& critic,Net& updated,const std::vector<float>& gait,const std::vector<float>& motor){
    auto w=start.w;const int prior=w.last_action,abs_rate=std::abs(prior%5-2);
    if(!chooser::ready(w)||!abs_rate||prior/5!=factual/5)throw std::runtime_error("Unexpected archived request");
    const int forced=prior/5*5+(kind==0?prior%5:kind==1?2:4-prior%5);
    const auto entry_velocity=rolling(w);const auto unit=entry_velocity/phys::norm(entry_velocity);
    if(phys::norm(entry_velocity)<.001f)throw std::runtime_error("Ambiguous entry course");
    const auto pos0=w.pose.com_m;auto last_v=entry_velocity;
    double travel=0,yaw=0,elapsed=0,stall=0,longest_stall=0,near=0,longest_near=0,min_gap=1000*clearance(w),weight=1,total=0;
    for(int t=0;t<24&&!w.fault;++t){
        float obs[chooser::inputs],lp[chooser::actions];
        chooser::observe(w,larger_pond,obs,6);actor.forward(obs,1);critic.forward(obs,1);
        const float value=critic.output()[0];cudarl::rl::log_softmax(actor.output(),chooser::actions,lp);
        // Seed 0 reproduces the collector's random numbers. Other seeds are independent
        // of action and shared by all three branches from this snapshot.
        const float u=cudarl::rng::uniform(20261124u+rep*1009u,slot+t,lane);
        const int sampled=cudarl::rl::sample_action(lp,chooser::actions,u,false),action=t?sampled:forced;
        float p_after=0;
        if(!t){float post[chooser::actions];updated.forward(obs,1);
            cudarl::rl::log_softmax(updated.output(),chooser::actions,post);p_after=std::exp(post[action]);}
        if(!t&&rep==0&&sampled!=factual)throw std::runtime_error("Historical draw mismatch");
        const auto entry=w.pose.com_m;const int visits=w.visits;
        const bool tangent=start.tangent&&clearance(w)>0&&clearance(w)<=tail::near_shore_m;
        if(!chooser::accept(w,action))throw std::runtime_error("Invalid request");
        bool stayed=true;float transport=0,stall_cost=0,visit=0,stop=0,native_base=0,dt=0;
        while(!chooser::ready(w)&&!w.fault){
            auto prior_world=w;
            const auto r=chooser::advance(w,gait.data(),motor.data(),larger_pond,4,tangent);
            if(r.fault&&r.fault!=chooser::Clearance&&r.fault!=chooser::PoseEnvelope&&r.fault!=chooser::CueUnavailable)
                throw std::runtime_error("Invalid native physics");
            native_base+=r.reward;stayed&=r.stayed_near;
            const auto delta=tail::chooser::horizontal(w.pose.com_m-prior_world.pose.com_m);
            travel+=phys::norm(delta)*1000;const double gap=1000*clearance(w);min_gap=std::min(min_gap,gap);
            const float seconds=r.controls*tail::motor_control_s;dt+=seconds;
            if(w.fault){stop=-5;break;}
            const auto time=w.motor.navigation.motion.controls;
            const float speed=phys::norm(tail::fast::feedback_sample(w.motor).velocity_m_s);
            if(speed>=.006f)transport+=seconds*.04f*(.05f+.95f*tail::chooser::novelty_at(prior_world,w.pose.com_m,time));
            else stall_cost-=seconds*.10f;
            visit+=tail::chooser::visit_reward_at(prior_world,w.pose.com_m,time,speed);
            auto velocity=rolling(w);const float observed=phys::norm(velocity);
            if(observed>.001f&&phys::norm(last_v)>.001f)yaw+=tail::yaw_offset_error(last_v,velocity)*180./tail::pi;
            last_v=velocity;
            const auto& motion=w.motor.navigation.motion;
            const auto history=[&](int back){
                return back==0?w.pose.com_m:motion.history[
                    (motion.history_next+tail::turn_history_controls-back)%tail::turn_history_controls];};
            for(int back=r.controls-1;back>=0;--back){
                const float speed=phys::norm(tail::chooser::horizontal(history(back)-history(back+25)))/.5f;
                stall=speed<.006f?stall+tail::motor_control_s:0;
                longest_stall=std::max(longest_stall,stall);
            }
            near=observed>=.006f&&gap>0&&gap<=20?near+seconds:0;
            longest_near=std::max(longest_near,near);
        }
        if(std::abs(native_base-transport-visit-stall_cost-stop)>2.e-5f)throw std::runtime_error("Base reward decomposition mismatch");
        const float regional=w.fault?0:tail::regional::reward_per_region*tail::regional::new_regions(w,visits);
        const float tangent_reward=tangent&&stayed&&!w.fault?shore_credit(entry,w.pose.com_m,dt):0;
        const float reward=native_base+regional+tangent_reward;
        total+=weight*reward;weight*=discount;elapsed+=dt;
        float end_value=0;
        if(!w.fault){chooser::observe(w,larger_pond,obs,6);critic.forward(obs,1);end_value=critic.output()[0];}
        out<<slot<<','<<lane<<','<<rep<<','<<kind<<','<<t<<','<<action<<','<<int(t==0 && action==factual)<<','
           <<value<<','<<end_value<<','<<std::exp(lp[action])<<','<<p_after<<','<<transport<<','<<visit<<','<<stall_cost<<','<<stop
           <<','<<regional<<','<<tangent_reward<<','<<reward<<','<<total<<','<<elapsed<<','<<min_gap<<','<<1000*clearance(w)
           <<','<<travel<<','<<1000*phys::dot(w.pose.com_m-pos0,unit)<<','<<yaw<<','<<1000*phys::norm(rolling(w))<<','
           <<longest_stall<<','<<longest_near<<','<<w.fault<<','<<(start.limit&&w.motor.navigation.motion.controls-start.origin>=start.limit)<<'\n';
    }
}
int main(int argc,char** argv){try{
    if(argc!=7)throw std::runtime_error("Expected gait motor states replay-directory post-actor fresh-output");
    const auto gait=tail::read_navigation_weights(argv[1],tail::NavigationMode::Gait);
    auto m=tail::steering::read_model(argv[2]);auto motor=m.weights;
    motor.insert(motor.end(),m.frozen_skip.begin(),m.frozen_skip.end());
    const fs::path replay=argv[4],out=argv[6];if(!fs::create_directory(out))throw std::runtime_error("Output exists");
    const auto post=chooser::read_weights(argv[5]);
    const auto raw=cp::read((replay/"networks.bin").string());cp::Reader nets{raw};
    const auto c=nets.array<float>(10000),a=nets.array<float>(10000);nets.finish();
    tail::dual_forecast::host_map(larger_pond);
    std::ifstream list(argv[3]);int slot,lane,action;std::vector<std::future<void>> jobs;
    while(list>>slot>>lane>>action){
        jobs.push_back(std::async(std::launch::async,[&,slot,lane,action]{
            const auto bytes=cp::read((replay/(std::to_string(lane)+".bin")).string());cp::Reader reader{bytes};
            Snapshot snap{reader.value<chooser::World>(),reader.value<int>(),reader.value<int>(),reader.value<bool>()};reader.finish();
            Net actor(chooser::actor_spec()),critic({{chooser::inputs,32,1},{cudarl::nn::Activation::Tanh,cudarl::nn::Activation::Identity}});
            actor.params()=a;critic.params()=c;
            Net updated(chooser::actor_spec());updated.params()=post;
            std::ofstream steps(out/(std::to_string(lane)+".csv"));steps.exceptions(std::ios::failbit|std::ios::badbit);
            steps<<std::setprecision(10)<<"slot,lane,rep,kind,step,action,factual,V,Vnext,p,p_after_first,transport,visit,stall,stop,regional,tangent,reward,discounted,seconds,min_gap_mm,gap_mm,path_mm,forward_mm,turn_deg,rolling_mm_s,max_stall_s,max_near_s,fault,training_clock_expired\n";
            for(int rep=0;rep<4;++rep)for(int kind=0;kind<3;++kind)branch(steps,snap,slot,lane,action,rep,kind,actor,critic,updated,gait,motor);
        }));
    }
    if(jobs.size()!=18)throw std::runtime_error("Missing snapshots");
    for(auto& job:jobs)job.get();
    std::cout<<"18 states, four matched random streams, three requests, zero optimizer updates\n";return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}

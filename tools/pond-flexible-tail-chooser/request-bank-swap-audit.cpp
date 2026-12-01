// The capture mode is the original development evaluator. Scoring below forks
// its complete pre-action world and uses the moving-approach training reward.
#define main development_capture_main
#include "rate-evaluate.cpp"
#undef main
#include "region_credit.h"
#include "rl/ppo_math.h"

namespace bank_swap {
namespace cp=cudarl::checkpoint;
using Net=cudarl::nn::CpuMlp<float>;
constexpr int credit_steps=24;
constexpr float gamma=.994f, lambda=.98f;

struct Weights {
    std::vector<float> actor, critic, collection_critic;
};
Weights load_weights(const fs::path& dir,int index,const std::vector<float>& collection){
    const std::string suffix=std::to_string(index)+".bin";
    auto bytes=cp::read((dir/("optimizer-"+suffix)).string());
    cp::Reader r{bytes};
    if(r.value<uint32_t>()!=1 || r.value<int>()!=index || r.value<uint32_t>()!=20261124 ||
       r.value<float>()!=gamma || r.value<float>()!=lambda) throw std::runtime_error("Optimizer binding mismatch");
    Weights w{r.array<float>(),r.array<float>(),collection};
    if(w.actor!=chooser::read_weights((dir/("actor-"+suffix)).string()))
        throw std::runtime_error("Actor differs from optimizer checkpoint");
    return w;
}
V velocity(const chooser::World& w){
    return horizontal(tail::turn_course(w.motor.navigation.motion,w.pose.com_m,tail::steering_history_controls))/
        (tail::steering_history_controls*tail::motor_control_s);
}
double angle(V v){return std::atan2(-double(v.z),double(v.x))*180./tail::pi;}
struct Reward {float transport=0,visit=0,regional=0,stall=0,stop=0;};
void score_branch(const chooser::World& snapshot,const Weights& weights,int policy,int first_action,int replicate,
                  const std::vector<float>& gait,const std::vector<float>& motor,std::ostream& out,int greedy_limit=149){
    chooser::World w=snapshot;
    Net actor(chooser::actor_spec());
    const cudarl::nn::MlpSpec value_spec{{chooser::inputs,32,1},{cudarl::nn::Activation::Tanh,cudarl::nn::Activation::Identity}};
    Net critic(value_spec),collection(value_spec);
    actor.params()=weights.actor;critic.params()=weights.critic;collection.params()=weights.collection_critic;
    const bool greedy=replicate<0;
    const int limit=greedy?greedy_limit:credit_steps;
    int elapsed=0;
    float obs[chooser::inputs];
    chooser::observe(w,larger_pond,obs,6);
    for(int t=0;t<limit&&!w.fault;++t){
        actor.forward(obs,1);critic.forward(obs,1);collection.forward(obs,1);
        const float v=critic.output()[0],v0=collection.output()[0];
        float lp[chooser::actions];
        cudarl::rl::log_softmax(actor.output(),chooser::actions,lp);
        const float u=cudarl::rng::uniform(20261127u,uint32_t(replicate+1),uint32_t(t));
        const int action=t?cudarl::rl::sample_action(lp,chooser::actions,u,greedy):first_action;
        if(!chooser::accept(w,action))throw std::runtime_error("Invalid branch request");
        const int visits=w.visits;
        Reward parts;
        float base=0; double min_gap=std::numeric_limits<double>::infinity(),path_m=0,turn=0;
        auto last_velocity=velocity(w);
        while(!chooser::ready(w)&&!w.fault){
            auto before=w;
            auto segment=chooser::advance(w,gait.data(),motor.data(),larger_pond,4);
            elapsed+=segment.accepted_substeps;
            base+=segment.reward;
            min_gap=std::min(min_gap,double(w.motor.min_gap_m)*1000.);
            path_m+=physics::norm(horizontal(w.pose.com_m-before.pose.com_m));
            auto now=velocity(w);
            if(physics::norm(last_velocity)>.001f && physics::norm(now)>.001f)
                turn+=tail::yaw_offset_error(last_velocity,now)*180./tail::pi;
            last_velocity=now;
            if(w.fault){
                if(w.fault!=chooser::Clearance && w.fault!=chooser::PoseEnvelope && w.fault!=chooser::CueUnavailable)
                    throw std::runtime_error("Unanticipated physics fault");
                parts.stop=-5.f;break;
            }
            const float dt=segment.controls*tail::motor_control_s;
            const int clock=w.motor.navigation.motion.controls;
            const float speed=physics::norm(tail::fast::feedback_sample(w.motor).velocity_m_s);
            if(speed>=.006f) parts.transport+=.04f*dt*(.05f+.95f*tail::chooser::novelty_at(before,w.pose.com_m,clock));
            else parts.stall-=.10f*dt;
            parts.visit+=tail::chooser::visit_reward_at(before,w.pose.com_m,clock,speed);
        }
        if(std::abs(base-parts.stop-parts.visit-parts.transport-parts.stall)>2.e-5f)
            throw std::runtime_error("Native base reward failed reconciliation");
        if(!w.fault)parts.regional=tail::regional::reward_per_region*tail::regional::new_regions(w,visits);
        float next=0,next0=0;
        if(!w.fault){
            chooser::observe(w,larger_pond,obs,6);
            critic.forward(obs,1);collection.forward(obs,1);
            next=critic.output()[0];next0=collection.output()[0];
        }
        const auto facing=w.motor.navigation.motion.body.orientation.rotate({1,0,0});
        out<<policy<<','<<first_action<<','<<replicate<<','<<t<<','<<action<<','<<std::exp(lp[action])
           <<','<<v<<','<<next<<','<<v0<<','<<next0<<','<<parts.transport<<','<<parts.visit<<','<<parts.regional
           <<','<<parts.stall<<','<<parts.stop<<",0,"<<base+parts.regional<<','<<w.fault<<','<<elapsed
           <<','<<w.pose.com_m.x<<','<<w.pose.com_m.y<<','<<w.pose.com_m.z<<','<<angle(facing)
           <<','<<angle(w.motor.navigation.motion.request.heading)<<','<<angle(velocity(w))
           <<','<<1000.*physics::norm(velocity(w))<<','<<turn<<','<<path_m*1000.
           <<','<<min_gap<<','<<1000.*tail::shoreline_clearance_m(larger_pond,w.motor.navigation.motion.body,w.pose)<<'\n';
    }
}
int audit(int argc,char** argv){
    if(argc!=8)throw std::runtime_error("Expected score gait motor captured-world training-dir original-nets output");
    const auto gait=tail::read_navigation_weights(argv[2],tail::NavigationMode::Gait);
    auto model=tail::steering::read_model(argv[3]);auto motor=model.weights;
    motor.insert(motor.end(),model.frozen_skip.begin(),model.frozen_skip.end());
    auto bytes=cp::read(argv[4]);cp::Reader state{bytes};
    if(state.value<uint32_t>()!=1)throw std::runtime_error("Unknown capture");
    const auto world=state.value<chooser::World>();state.finish();
    if(!chooser::ready(world))throw std::runtime_error("Capture is not at a decision");
    auto old_bytes=cp::read(argv[6]);cp::Reader nets{old_bytes};
    auto old_critic=nets.array<float>();(void)nets.array<float>();nets.finish();
    const Weights models[]={load_weights(argv[5],1,old_critic),load_weights(argv[5],2,old_critic)};
    const fs::path output=argv[7];if(!fs::create_directory(output))throw std::runtime_error("Output exists");
    tail::dual_forecast::host_map(larger_pond);
    float obs[chooser::inputs];chooser::observe(world,larger_pond,obs,6);
    std::ofstream inputs(output/"inputs.csv");inputs<<std::setprecision(10)<<"index,value\n";
    for(int i=0;i<chooser::inputs;++i)inputs<<i<<','<<obs[i]<<'\n';
    const auto permutation=cudarl::rl::make_permutation(24576,cudarl::rng::bits(20261124,1,0));
    std::ofstream indices(output/"minibatch-2.csv");indices<<"row\n";
    for(int i=1024;i<2048;++i)indices<<cudarl::rl::permute(permutation,i)<<'\n';
    // Match random uniforms across starting actions and policies. Parallelize
    // independent streams, never the chronology of an individual trajectory.
    auto job=[&](int rep){
        std::ofstream out(output/("continuations-"+std::to_string(rep)+".csv"));
        out.exceptions(std::ios::badbit|std::ios::failbit);
        out<<std::setprecision(10)<<"policy,first,rep,t,action,p,V,Vnext,V0,V0next,transport,visit,regional,stall,stop,tangent,reward,fault,substeps,x,y,z,facing,heading,course,rolling_mm_s,turn_deg,path_mm,min_motor_gap_mm,shore_gap_mm\n";
        for(int i=0;i<2;++i)for(int a:{4,9})score_branch(world,models[i],i+1,a,rep,gait,motor,out);
    };
    job(-1);
    for(int first=0;first<32;first+=8){
        std::vector<std::future<void>> jobs;
        for(int i=first;i<first+8;++i)jobs.push_back(std::async(std::launch::async,job,i));
        for(auto& j:jobs)j.get();
    }
    return 0;
}
int forecast_credit(int argc,char** argv){
    if(argc!=7)throw std::runtime_error("Expected forecast-credit gait motor state optimizer-directory output");
    const auto gait=tail::read_navigation_weights(argv[2],tail::NavigationMode::Gait);
    auto m=tail::steering::read_model(argv[3]);auto motor=m.weights;
    motor.insert(motor.end(),m.frozen_skip.begin(),m.frozen_skip.end());
    const auto bytes=cp::read(argv[4]);cp::Reader r{bytes};
    if(r.value<uint32_t>()!=1)throw std::runtime_error("Unexpected state schema");
    const auto w=r.value<chooser::World>();r.finish();
    if(!chooser::ready(w)||w.accepted_substeps!=1920)throw std::runtime_error("Invalid fork");
    auto weights=load_weights(argv[5],1,{});
    weights.collection_critic=weights.critic; // The one-step critic would collect the next rollout.
    const fs::path dir=argv[6];
    if(!fs::create_directory(dir))throw std::runtime_error("Output exists");
    tail::dual_forecast::host_map(larger_pond);
    const auto predicted=tail::dual_forecast::forecast(w.motor,larger_pond,true);
    if(!predicted.valid)throw std::runtime_error("Course forecast unavailable");
    float obs[chooser::inputs],lp[chooser::actions];
    chooser::observe(w,larger_pond,obs,6);
    Net actor(chooser::actor_spec());actor.params()=weights.actor;actor.forward(obs,1);
    cudarl::rl::log_softmax(actor.output(),chooser::actions,lp);
    std::ofstream p(dir/"forecast.csv");p.exceptions(std::ios::badbit|std::ios::failbit);
    p<<std::setprecision(10)<<"action,logit,prob,held_mm,pulse_mm,held_input,pulse_input\n";
    for(int a=0;a<chooser::actions;++a)p<<a<<','<<actor.output()[a]<<','<<std::exp(lp[a])<<','
        <<1000.*predicted.held[a]<<','<<1000.*predicted.pulse[a]<<','<<obs[35+a]<<','<<obs[50+a]<<'\n';
    // Calibrate each forecast on its own assumed sequence over the modeled 24 seconds.
    std::ofstream cal(dir/"calibration.csv");cal.exceptions(std::ios::badbit|std::ios::failbit);
    cal<<std::setprecision(12)<<"action,pulse,min_bound_mm,fault,accepted_substeps\n";
    for(int a:{5,9,10,14})for(int pulse:{0,1}){
        auto b=w;
        for(int t=0;t<30&&!b.fault;++t){
            if(!chooser::accept(b,pulse&&t?a/5*5+2:a))throw std::runtime_error("Calibration request failed");
            while(!chooser::ready(b)&&!b.fault)chooser::advance(b,gait.data(),motor.data(),larger_pond,4);
        }
        if(b.fault&&b.fault!=chooser::Clearance)throw std::runtime_error("Unexpected calibration stop");
        cal<<a<<','<<pulse<<','<<1000.*b.min_gap_m<<','<<b.fault<<','<<b.accepted_substeps<<'\n';
    }
    auto replay=[&](int rep){
        std::ofstream out(dir/("rep-"+std::to_string(rep)+".csv"));out.exceptions(std::ios::badbit|std::ios::failbit);
        out<<std::setprecision(10)<<"policy,first,rep,t,action,p,V,Vnext,V0,V0next,transport,visit,regional,stall,stop,tangent,reward,fault,substeps,x,y,z,facing,heading,course,rolling_mm_s,turn_deg,path_mm,min_motor_gap_mm,shore_gap_mm\n";
        for(int a:{5,9,10,14})score_branch(w,weights,1,a,rep,gait,motor,out,147);
    };
    replay(-1);
    for(int n=0;n<16;n+=4){
        std::vector<std::future<void>> jobs;
        for(int j=n;j<n+4;++j)jobs.push_back(std::async(std::launch::async,replay,j));
        for(auto& job:jobs)job.get();
    }
    return 0;
}
#include "perimeter-replay.h"
} // namespace bank_swap
int main(int argc,char** argv){
    if(argc>1&&std::string(argv[1])=="perimeter"){
        try{return bank_swap::perimeter(argc,argv);}
        catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
    }
    if(argc>1&&std::string(argv[1])=="forecast-credit"){
        try{return bank_swap::forecast_credit(argc,argv);}
        catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
    }
    if(argc>1&&std::string(argv[1])=="score"){
        try{return bank_swap::audit(argc,argv);}
        catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
    }
    return development_capture_main(argc,argv);
}

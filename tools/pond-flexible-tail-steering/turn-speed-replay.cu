// Offline reconstruction of saved behavior distributions. Never call optimize.
#define main unused_training_main
#include "train.cu"
#undef main
int main(int argc,char** argv)try{
    const bool probe_zero=argc==9&&std::string(argv[8])=="diagnose-zero-skip";
    if(argc!=8&&!probe_zero)throw std::runtime_error("gait actor starts checkpoints first last new_csv [diagnose-zero-skip]");
    host_feedback_mode=fast::FeedbackMode::PhaseAware;
    host_program_config=tail::steering::read_program_config("rate-response","baseline");
#ifdef CUDARL_SPEED_ERROR
    host_program_config.study=tail::steering::Study::SpeedError;
#endif
    host_policy_model=tail::steering::read_model(argv[2]);
#ifdef CUDARL_SPLIT_MOTOR
    host_program_config.study=tail::steering::Study::Split;
    host_policy_model=tail::steering::initial_program_model(host_policy_model,host_program_config.study);
#endif
    host_practice=Practice::Mixed15And30;
    const auto fitted=tail::read_navigation_weights(argv[1],tail::NavigationMode::Gait);
    const auto initial=tail::read_navigation_worlds(argv[3]);
    const fs::path dir=argv[4];
    const int first=std::stoi(argv[5]),last=std::stoi(argv[6]);
    if(fs::exists(argv[7])||first<1||first>last||last-first>=8)throw std::runtime_error("Invalid replay");
    std::ofstream f(argv[7]);f.exceptions(std::ios::failbit|std::ios::badbit);
    f<<std::setprecision(11)<<"update,request,rate,count,over30,over60,over90,over120,over150,positive90,zero_signal,max_abs,mean_reward,exact_endpoints,changes,speed_changes,rate_changes,reversals,releases,launches\n";
    size_t bytes=0;
    CUDA_CHECK_THROW(cudaDeviceGetLimit(&bytes,cudaLimitStackSize));
    CUDA_CHECK_THROW(cudaDeviceSetLimit(cudaLimitStackSize,(std::max)(bytes,size_t{16384})));
    Stream stream;
    Rollout roll;
    device_ptr<tail::NavigationWorld> starts(initial.size());
    device_ptr<float> gait(fitted.size());
    starts.copy_from_host(initial.data(),initial.size());gait.copy_from_host(fitted.data(),fitted.size());
    if(probe_zero){
        std::cerr<<"Diagnostic only: zero frozen skip in reconstruction\n";
        zero(roll.frozen_skip.get(),roll.frozen_skip.size_bytes(),stream.value);
    }else roll.frozen_skip.copy_from_host(host_policy_model.frozen_skip.data(),96);
    const float sigma[3]={log_std,log_std,log_std};
    roll.sigma.copy_from_host(sigma,3);
    nn::GpuMlp actor(actor_spec(),batch_size,seed);
    nn::MlpSpec cs{{critic_channels,32,1},{nn::Activation::Tanh,nn::Activation::Identity}};
    nn::GpuMlp critic(cs,batch_size,seed+1);
    auto load=[&](int n){
        auto state=read_parent(cp::read((dir/("session-"+std::to_string(n)+".bin")).string()),CUDARL_STEERING_TASK_ID);
        if(state.completed!=n||state.gait!=cp::checksum(cp::read(argv[1]))||state.starts!=cp::checksum(cp::read(argv[3]))||
           state.offset!=cp::checksum(cp::read(argv[2])))throw std::runtime_error("Mismatched inputs");
        return state;
    };
    auto source=load(first-1);
    for(int u=first;u<=last;u++){
        auto expected=load(u);
        host_sampling_update_origin=int(source.rng/decisions)-(u-1);
        actor.set_params(source.actor);critic.set_params(source.critic);
        roll.lanes.copy_from_host(source.lanes.data(),worlds);
        roll.counts.copy_from_host(source.counts.data(),worlds);
        const int healthy=INT_MAX;
        roll.first_fault.copy_from_host(&healthy,1);
        // Replay uploads use the default stream, collection uses a
        // nonblocking stream. All checkpoint bytes must arrive first.
        CUDA_CHECK_THROW(cudaStreamSynchronize(nullptr));
        zero(roll.fault_codes.get(),roll.fault_codes.size_bytes(),stream.value);
        zero(roll.nonfinite.get(),roll.nonfinite.size_bytes(),stream.value);
        Ledger ledger;
        const float reward=collect(roll,actor,critic,starts,gait,ledger,u,stream.value);
        CUDA_CHECK_THROW(cudaStreamSynchronize(stream.value));
        std::vector<Lane> states(worlds); std::vector<Counts> counters(worlds);
        roll.lanes.copy_to_host(states.data(),worlds);roll.counts.copy_to_host(counters.data(),worlds);
        if(std::memcmp(states.data(),expected.lanes.data(),sizeof(Lane)*worlds)||
           std::memcmp(counters.data(),expected.counts.data(),sizeof(Counts)*worlds)){
            int bad_states=0,bad_counts=0;
            for(int row=0;row<worlds;++row){
                if(std::memcmp(&states[row],&expected.lanes[row],sizeof(Lane)) && ++bad_states<=3){
                    const auto a=reinterpret_cast<const uint8_t*>(&states[row]);
                    const auto b=reinterpret_cast<const uint8_t*>(&expected.lanes[row]);
                    const auto offset=std::mismatch(a,a+sizeof(Lane),b).first-a;
                    std::cerr<<"state "<<row<<" byte "<<offset<<" speed "<<std::setprecision(12)
                             <<states[row].state.rolling_speed_m_s<<" vs "<<expected.lanes[row].state.rolling_speed_m_s<<'\n';
                }
                if(std::memcmp(&counters[row],&expected.counts[row],sizeof(Counts)))++bad_counts;
            }
            std::cerr<<"changed states="<<bad_states<<" counters="<<bad_counts<<" reward="<<std::setprecision(12)<<reward<<'\n';
            throw std::runtime_error("Checkpoint outcome mismatch at "+std::to_string(u));
        }
        std::vector<float> x(rows*channels);roll.observation.copy_to_host(x.data(),x.size());
        struct Stats{int n=0,over[5]{},pos=0,zeros=0,changes=0,speed=0,rate=0,reverse=0,release=0,launch=0;double maxErr=0;};
        std::vector<float> done(rows),crit(rows*critic_channels);
        roll.done.copy_to_host(done.data(),rows);
        roll.critic_observation.copy_to_host(crit.data(),crit.size());
        Stats bins[3][9]{};
        for(int i=0;i<rows;i++){
            const auto* v=x.data()+channels*i;
            const int speed=int(lroundf(8.f*(v[13]+1))),rate=int(lroundf(v[14]*8.f));
            if((speed!=6&&speed!=8&&speed!=12)||rate%2||abs(rate)>8||abs(rate)==6)throw std::runtime_error("Bad command");
            auto& b=bins[speed==6?0:speed==8?1:2][(rate+8)/2];++b.n;
#ifdef CUDARL_DIVERSE_REQUESTS
            const auto* c=crit.data()+i*critic_channels;
            if(std::abs(c[21]-(v[13]+1.f))>1.e-5f || c[24]!=v[13] || c[25]!=v[14])
                throw std::runtime_error("Conflicting command features");
            const int index=i%worlds;
            const auto& prior=source.lanes[index];
            const bool reset=i<worlds?prior.needs_start:done[i-worlds]!=0;
            if(reset){
                if(v[4]==0.f&&v[14]==0.f&&c[0]==0.f&&c[2]==0.f)++b.launch;
            }else{
                auto prev=prior;
                if(i<worlds)prev.state.navigation.motion.controls-=action_controls;
                const auto cfg=lane_program_config(prev,index,host_program_config);
                const int oldRate=i<worlds?int(lroundf(cfg.desired_course_rate_rad_s*180.f/tail::pi)):
                    int(lroundf(8.f*x[(i-worlds)*channels+14]));
                const int oldSpeed=i<worlds?int(lroundf(1000.f*cfg.target_speed_m_s)):
                    int(lroundf(8.f*(x[(i-worlds)*channels+13]+1)));
                b.changes+=rate!=oldRate||speed!=oldSpeed;
                b.rate+=rate!=oldRate;b.speed+=speed!=oldSpeed;
                b.reverse+=rate*oldRate<0;b.release+=rate==0&&oldRate!=0;
            }
#endif
            const double error=v[4]*90.;
            b.maxErr=(std::max)(b.maxErr,std::abs(error));b.pos+=error>90.;b.zeros+=error==0.;
            for(int j=0;j<5;j++)b.over[j]+=std::abs(error)>30.*(j+1);
        }
        for(int i=0;i<3;i++)for(int j=0;j<9;j++){
            const auto& b=bins[i][j];if(!b.n)continue;
            f<<u<<','<<(i==0?6:i==1?8:12)<<','<<(j*2-8)<<','<<b.n;
            for(auto count:b.over)f<<','<<count;
            f<<','<<b.pos<<','<<b.zeros<<','<<b.maxErr<<','<<reward<<','<<worlds<<','
             <<b.changes<<','<<b.speed<<','<<b.rate<<','<<b.reverse<<','<<b.release<<','<<b.launch<<'\n';
        }
        source=std::move(expected);
    }
    std::cout<<"Verified "<<(last-first+1)*worlds<<" lane endpoints. Zero optimizer steps.\n";
    return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 2;}

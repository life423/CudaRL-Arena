// Read-only entry point. Reuse the original collection kernels and snapshot complete
// pre-action lanes. This executable never calls optimize, backward, or Adam step.
#define main unused_training_entry_point
#include "train.cu"
#undef main

namespace {
template<class T> std::vector<T> host(const device_ptr<T>& buf) {
    std::vector<T> v(buf.size());buf.copy_to_host(v.data(),v.size());return v;
}
int replay(int argc,char** argv) {
    if(argc!=8)throw std::runtime_error("Expected gait motor starts session0 actor1 state-list fresh-directory");
    static_assert(worlds==1024 && decisions==24 && channels==65);
    const fs::path out=argv[7];
    if(!fs::create_directory(out))throw std::runtime_error("Output exists");
    std::vector<std::array<int,3>> selected;
    std::ifstream selection(argv[6]);int slot,lane,action;
    while(selection>>slot>>lane>>action)selected.push_back({slot,lane,action});
    if(selected.size()!=18)throw std::runtime_error("Expected 18 stratified samples");
    auto model=tail::steering::read_model(argv[2]);auto packed=model.weights;
    packed.insert(packed.end(),model.frozen_skip.begin(),model.frozen_skip.end());
    const auto poses=depth_practice_starts(tail::read_navigation_worlds(argv[3]));
    const auto fitted=tail::read_navigation_weights(argv[1],tail::NavigationMode::Gait);
    const auto checksum=[](const char* f){return cudarl::checkpoint::checksum(cudarl::checkpoint::read(f));};
    RateIdentity id{checksum(argv[1]),checksum(argv[2]),checksum(argv[3]),model.kind,{}};
    id.config.study=tail::steering::Study::Rate;id.config.material=model.material;
    bind_rate_runtime(id);Stream stream;const auto s=stream.value;
    Rollout r;Ledger ledger;ledger.bank_curriculum=true;
    device_ptr<tail::NavigationWorld> starts(poses.size());starts.copy_from_host(poses.data(),poses.size());
    device_ptr<float> gait(fitted.size()),offset(packed.size());
    gait.copy_from_host(fitted.data(),fitted.size());offset.copy_from_host(packed.data(),packed.size());
    const nn::MlpSpec value_spec{{channels,32,1},{nn::Activation::Tanh,nn::Activation::Identity}};
    nn::GpuMlp actor(chooser::actor_spec(),worlds,seed),critic(value_spec,worlds,seed+1);
    nn::AdamConfig ac,cc;ac.lr=.0003f;cc.lr=.001f;ac.max_grad_norm=cc.max_grad_norm=1;
    nn::GpuAdam old_actor(actor.num_params(),ac),old_critic(critic.num_params(),cc);
    const int empty=INT_MAX;r.first_fault.copy_from_host(&empty,1);
    zero(r.fault_code.get(),r.fault_code.size_bytes(),s);
    rate_restore(cudarl::checkpoint::read(argv[4]),r,actor,critic,old_actor,old_critic,ledger,id,s);
    if(ledger.completed!=0)throw std::runtime_error("Expected pre-update checkpoint");
    cudarl::checkpoint::Writer weights;weights.array(critic.get_params());weights.array(actor.get_params());
    cudarl::checkpoint::write_atomic((out/"networks.bin").string(),weights.data);
    constexpr int blocks=worlds/lane_threads;
    for(int t=0;t<decisions;++t){
        const int k=t*worlds;
        start_needed_lanes<<<blocks,lane_threads,0,s>>>(r.lanes.get(),r.counts.get(),starts.get(),int(poses.size()),
            gait.get(),offset.get(),larger_pond,true,r.first_fault.get(),r.fault_code.get(),r.episodes.get());
        check_launch();
        for(auto key:selected)if(key[0]==t){
            Lane saved;EpisodeInfo episode;
            CUDA_CHECK_THROW(cudaMemcpyAsync(&saved,r.lanes.get()+key[1],sizeof(saved),cudaMemcpyDeviceToHost,s));
            CUDA_CHECK_THROW(cudaMemcpyAsync(&episode,r.episodes.get()+key[1],sizeof(episode),cudaMemcpyDeviceToHost,s));
            CUDA_CHECK_THROW(cudaStreamSynchronize(s));
            if(saved.needs_start||!chooser::ready(saved.state))throw std::runtime_error("Invalid decision snapshot");
            cudarl::checkpoint::Writer writer;writer.value(saved.state);writer.value(episode.first_decision_control);
            writer.value(practice_limit(key[1]));writer.value(practice_for(key[1])==Practice::Tangent);
            cudarl::checkpoint::write_atomic((out/(std::to_string(key[1])+".bin")).string(),writer.data);
        }
        auto* obs=r.obs.get()+k*channels;
        observe_lanes<<<blocks,lane_threads,0,s>>>(r.lanes.get(),larger_pond,obs,r.first_fault.get(),
            r.fault_code.get(),collector_distant_default,r.forecasts.get());check_launch();
        actor.forward(obs,worlds,s);critic.forward(obs,worlds,s);
        copy_device(r.logits.get()+k*actions,actor.output(),worlds*actions,s);
        copy_device(r.value.get()+k,critic.output(),worlds,s);
        rl::sample_actions(actor.output(),worlds,actions,seed,t,false,r.action.get()+k,r.old_logp.get()+k,s);
        move_lanes<<<blocks,lane_threads,0,s>>>(r.lanes.get(),r.counts.get(),r.action.get()+k,r.old_logp.get()+k,
            r.value.get()+k,gait.get(),offset.get(),larger_pond,r.reward.get()+k,r.done.get()+k,r.first_fault.get(),
            r.fault_code.get(),r.forecasts.get(),r.maneuver_decisions.get()+k,r.region_hits.get()+k,
            r.episodes.get(),r.truncated.get()+k);check_launch();
        observe_time_limits<<<blocks,lane_threads,0,s>>>(r.lanes.get(),r.truncated.get()+k,larger_pond,r.final_obs.get());
        critic.forward(r.final_obs.get(),worlds,s);copy_device(r.terminal_value.get()+k,critic.output(),worlds,s);
    }
    observe_lanes<<<blocks,lane_threads,0,s>>>(r.lanes.get(),larger_pond,r.final_obs.get(),r.first_fault.get(),r.fault_code.get());
    critic.forward(r.final_obs.get(),worlds,s);copy_device(r.final_value.get(),critic.output(),worlds,s);
    rl::compute_gae(decisions,worlds,r.reward.get(),r.value.get(),r.done.get(),r.truncated.get(),
        r.terminal_value.get(),r.final_value.get(),gamma,lambda,r.advantage.get(),r.target_return.get(),s);
    rl::mean_std(r.advantage.get(),rows,r.advantage_stats.get(),s);CUDA_CHECK_THROW(cudaStreamSynchronize(s));
    if(host(r.first_fault)[0]!=INT_MAX)throw std::runtime_error("Replay failed a numerical guard");
    const auto obs=host(r.obs),before=host(r.logits),v=host(r.value),old=host(r.old_logp),adv=host(r.advantage),
        stats=host(r.advantage_stats),rew=host(r.reward),done=host(r.done),trunc=host(r.truncated),edge=host(r.final_value);
    const auto act=host(r.action);
    nn::CpuMlp<float> post(chooser::actor_spec());post.params()=chooser::read_weights(argv[5]);
    std::ofstream log(out/"reconstructed.csv");log.exceptions(std::ios::failbit|std::ios::badbit);
    log<<std::setprecision(10)<<"slot,lane,action,value,raw,norm,p_old,p_new,logp_error,reward,done,trunc,next_v,p_straight,p_reverse,gap_mm\n";
    for(int t=0;t<decisions;++t){
        post.forward(obs.data()+t*worlds*channels,worlds);
        for(int i=0;i<worlds;++i){
            const int k=t*worlds+i;const int a=act[k];float lp[actions],updated[actions];
            rl::log_softmax(before.data()+k*actions,actions,lp);rl::log_softmax(post.output()+i*actions,actions,updated);
            if(rl::sample_action(lp,actions,cudarl::rng::uniform(seed,t,i),false)!=a)throw std::runtime_error("Categorical draw mismatch");
            float straight=0,rev=0;const auto prev=obs[k*channels+27];
            for(int j=0;j<actions;++j){const auto rate=chooser::action_rate_deg_s(j);
                if(!rate)straight+=std::exp(lp[j]);if(rate*prev<0)rev+=std::exp(lp[j]);}
            log<<t<<','<<i<<','<<a<<','<<v[k]<<','<<adv[k]<<','<<(adv[k]-stats[0])/(stats[1]+1.e-8f)
               <<','<<std::exp(old[k])<<','<<std::exp(updated[a])<<','<<std::abs(lp[a]-old[k])<<','<<rew[k]
               <<','<<done[k]<<','<<trunc[k]<<','<<(done[k]?0:t+1<decisions?v[k+worlds]:edge[i])
               <<','<<straight<<','<<rev<<','<<50*obs[k*channels]<<'\n';
        }
    }
    std::cout<<"adv_mean "<<stats[0]<<" adv_sd "<<stats[1]<<" optimizer_steps 0\n";return 0;
}
}
int main(int argc,char** argv){try{return replay(argc,argv);}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}

// This study changes the timing head only. Motor, request selector, safety,
// rewards and elapsed time per GAE transition are identical in both arms.
namespace dur = tail::request_duration;
constexpr int duration_blocks = (worlds+63)/64;
constexpr int physics_blocks = (worlds+lane_threads-1)/lane_threads;

struct DurationData {
    device_ptr<dur::ClockState> clocks{worlds};
    device_ptr<float> features{rows*dur::inputs}, edge_features{worlds*dur::inputs};
    device_ptr<int> proposal{worlds}, applied{worlds};
    device_ptr<float> masked{worlds*3}, ignored_logp{worlds}, behavior{rows*3};
    device_ptr<float> minibatch{batch_size*dur::inputs}, grad{batch_size*3};
};
__global__ void timing_features(const float* observation,const float* request_logits,
    const dur::ClockState* clocks,float* features,int* proposals){
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=worlds)return;
    int request=0;
    for(int j=1;j<actions;++j)if(request_logits[i*actions+j]>request_logits[i*actions+request])request=j;
    proposals[i]=request;
    dur::features(observation+i*channels,clocks[i].remaining?clocks[i].request:request,
        clocks[i].remaining,features+i*dur::inputs);
}
__global__ void timing_mask(const float* raw,const float* features,bool fixed,float* out){
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=worlds)return;
    const bool locked=fixed || features[(i+1)*dur::inputs-1]>0;
    for(int j=0;j<3;++j)out[i*3+j]=locked?(j==0?0.f:-1000.f):raw[i*3+j];
}
__global__ void apply_timing(dur::ClockState* clocks,const int* proposal,const int* length,int* applied){
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<worlds)applied[i]=dur::dispatch(clocks[i],proposal[i],length[i]);
}
__global__ void end_timing(dur::ClockState* clocks,const float* done){
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<worlds && done[i])clocks[i]={};
}
__global__ void timing_kl(const float* before,const float* after,float* dest){
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=worlds)return;
    float p[3],q[3];rl::log_softmax(before+3*i,3,p);rl::log_softmax(after+3*i,3,q);
    float kl=0;for(int j=0;j<3;++j)kl+=expf(p[j])*(p[j]-q[j]);
    dest[i]=kl;
}
template<class T> std::vector<T> timing_read(const device_ptr<T>& data){
    std::vector<T> result(data.size());data.copy_to_host(result.data(),result.size());return result;
}
void timing_encode(nn::GpuMlp& selector,const float* observation,DurationData& d,float* features,
                   cudaStream_t stream){
    selector.forward(observation,worlds,stream);
    timing_features<<<duration_blocks,64,0,stream>>>(observation,selector.output(),d.clocks.get(),features,d.proposal.get());
    check_launch();
}

int duration_main(int argc,char** argv){
    static_assert(worlds==batch_size && decisions==24);
    if(argc!=9)throw std::runtime_error("duration trainer fixed|learned GAIT MOTOR STARTS PARENT_SESSION PARENT_TASK SELECTOR OUTPUT");
    const std::string arm=argv[1];
    if(arm!="fixed" && arm!="learned")throw std::runtime_error("Unknown duration arm");
    const bool fixed=arm=="fixed";
    const fs::path dir=fs::u8path(argv[8]);if(!fs::create_directory(dir))throw std::runtime_error("Output already exists");
    const auto started=Clock::now();
    const auto gait_weights=tail::read_navigation_weights(argv[2],tail::NavigationMode::Gait);
    const auto motor=tail::steering::read_model(argv[3]);
    tail::fast::validate_frozen_gait(gait_weights);tail::steering::validate_model(motor);
    auto packed=motor.weights;packed.insert(packed.end(),motor.frozen_skip.begin(),motor.frozen_skip.end());
    auto starts_host=depth_practice_starts(tail::read_navigation_worlds(argv[4]));
    RateIdentity id{cudarl::checkpoint::checksum(cudarl::checkpoint::read(argv[2])),
        cudarl::checkpoint::checksum(cudarl::checkpoint::read(argv[3])),
        cudarl::checkpoint::checksum(cudarl::checkpoint::read(argv[4])),motor.kind,{}};
    id.config.study=tail::steering::Study::Rate;id.config.material=motor.material;
    bind_rate_runtime(id);
    device_ptr<float> gait(gait_weights.size()),body(packed.size());
    device_ptr<tail::NavigationWorld> starts(starts_host.size());
    gait.copy_from_host(gait_weights.data(),gait_weights.size());body.copy_from_host(packed.data(),packed.size());
    starts.copy_from_host(starts_host.data(),starts_host.size());
    Stream owner;const auto stream=owner.value;
    Rollout r;Batch batch;DurationData d;Ledger ledger;ledger.bank_curriculum=true;
    const int no_fault=INT_MAX;r.first_fault.copy_from_host(&no_fault,1);
    zero(r.fault_code.get(),r.fault_code.size_bytes(),stream);
    zero(d.clocks.get(),d.clocks.size_bytes(),stream);
    nn::GpuMlp selector(chooser::actor_spec(),worlds,seed);
    nn::MlpSpec old_value_spec{{channels,32,1},{nn::Activation::Tanh,nn::Activation::Identity}};
    nn::GpuMlp parent_value(old_value_spec,worlds,seed);
    nn::AdamConfig ac,cc;ac.lr=.0003f;cc.lr=.001f;ac.max_grad_norm=cc.max_grad_norm=1.f;
    nn::GpuAdam inherited_actor(selector.num_params(),ac),inherited_value(parent_value.num_params(),cc);
    const auto parent=cudarl::checkpoint::read(argv[5]);
    rate_restore(parent,r,selector,parent_value,inherited_actor,inherited_value,ledger,id,stream,argv[6],channels,true);
    if(rate_payload(r,selector,parent_value,inherited_actor,inherited_value,ledger,id,stream,argv[6],channels,true)!=parent)
        throw std::runtime_error("Parent roundtrip differs");
    const auto selector_weights=chooser::read_weights(argv[7]);
    if(selector.get_params()!=selector_weights)throw std::runtime_error("Session and actor disagree");
    const auto selector_hash=cudarl::checkpoint::checksum(cudarl::checkpoint::read(argv[7]));
    fs::copy_file(argv[7],dir/"actor.bin");
    nn::GpuMlp timing(dur::spec(3),worlds,seed+4),value(dur::spec(1),worlds,seed+5);
    const auto old=parent_value.get_params();auto expanded=value.get_params();
    std::fill(expanded.begin(),expanded.end(),0.f);
    for(int h=0;h<32;++h)std::copy_n(old.data()+h*channels,channels,expanded.data()+h*dur::inputs);
    std::copy(old.begin()+old_value_spec.bias_offset(0),old.end(),expanded.begin()+value.spec().bias_offset(0));
    value.set_params(expanded);
    // Use sensory features already learned by the chooser, neutral initial duration logits.
    auto init=timing.get_params();std::fill(init.begin(),init.end(),0.f);
    for(int h=0;h<32;++h)std::copy_n(selector_weights.data()+h*channels,channels,init.data()+h*dur::inputs);
    std::copy_n(selector_weights.data()+chooser::actor_spec().bias_offset(0),32,init.data()+timing.spec().bias_offset(0));
    timing.set_params(init);nn::GpuAdam aa(timing.num_params(),ac),ca(value.num_params(),cc);
    const auto before=ledger.counts;
    Events ev;double physics_ms=0;
    for(int t=0;t<decisions;++t){
        if(elapsed(started)>360)throw std::runtime_error("Duration arm wall budget exhausted");
        const int first=t*worlds;
        float* observation=r.obs.get()+first*channels;float* feature=d.features.get()+first*dur::inputs;
        auto* duration=r.action.get()+first;auto* lp=r.old_logp.get()+first;
        start_needed_lanes<<<physics_blocks,lane_threads,0,stream>>>(r.lanes.get(),r.counts.get(),starts.get(),
            int(starts.size()),gait.get(),body.get(),larger_pond,true,r.first_fault.get(),r.fault_code.get(),r.episodes.get());
        observe_lanes<<<physics_blocks,lane_threads,0,stream>>>(r.lanes.get(),larger_pond,observation,r.first_fault.get(),
            r.fault_code.get(),collector_distant_default,r.forecasts.get());check_launch();
        timing_encode(selector,observation,d,feature,stream);
        timing.forward(feature,worlds,stream);value.forward(feature,worlds,stream);
        float* logits=d.behavior.get()+first*3;
        timing_mask<<<duration_blocks,64,0,stream>>>(timing.output(),feature,fixed,logits);
        copy_device(r.value.get()+first,value.output(),worlds,stream);
        rl::sample_actions(logits,worlds,3,seed+117,t,false,duration,lp,stream);
        apply_timing<<<duration_blocks,64,0,stream>>>(d.clocks.get(),d.proposal.get(),duration,d.applied.get());
        CUDA_CHECK_THROW(cudaEventRecord(ev.start,stream));
        move_lanes<<<physics_blocks,lane_threads,0,stream>>>(r.lanes.get(),r.counts.get(),d.applied.get(),lp,r.value.get()+first,
            gait.get(),body.get(),larger_pond,r.reward.get()+first,r.done.get()+first,r.first_fault.get(),r.fault_code.get(),
            r.forecasts.get(),r.maneuver_decisions.get()+first,r.region_hits.get()+first,r.episodes.get(),r.truncated.get()+first);
        CUDA_CHECK_THROW(cudaEventRecord(ev.end,stream));
        // Time limits bootstrap from the pre-reset body AND its outstanding commitment.
        observe_time_limits<<<physics_blocks,lane_threads,0,stream>>>(r.lanes.get(),r.truncated.get()+first,larger_pond,r.final_obs.get());
        timing_encode(selector,r.final_obs.get(),d,d.edge_features.get(),stream);
        value.forward(d.edge_features.get(),worlds,stream);copy_device(r.terminal_value.get()+first,value.output(),worlds,stream);
        end_timing<<<duration_blocks,64,0,stream>>>(d.clocks.get(),r.done.get()+first);
        check_launch();
        try {require_clear(r,ledger,stream,true);}
        catch(const std::exception&){
            std::cerr<<"physical slot "<<t<<", lane "<<ledger.first_fault_lane<<", fault code "<<ledger.first_fault_code<<'\n';
            throw;
        }
        float ms=0;CUDA_CHECK_THROW(cudaEventElapsedTime(&ms,ev.start,ev.end));physics_ms+=ms;
    }
    observe_lanes<<<physics_blocks,lane_threads,0,stream>>>(r.lanes.get(),larger_pond,r.final_obs.get(),r.first_fault.get(),r.fault_code.get());
    timing_encode(selector,r.final_obs.get(),d,d.edge_features.get(),stream);value.forward(d.edge_features.get(),worlds,stream);
    copy_device(r.final_value.get(),value.output(),worlds,stream);
    rl::compute_gae(decisions,worlds,r.reward.get(),r.value.get(),r.done.get(),r.truncated.get(),r.terminal_value.get(),
        r.final_value.get(),gamma,lambda,r.advantage.get(),r.target_return.get(),stream);
    audit(r.advantage.get(),rows,r,stream);audit(r.target_return.get(),rows,r,stream);require_clear(r,ledger,stream,false);
    const auto features=timing_read(d.features),behavior=timing_read(d.behavior),lp=timing_read(r.old_logp);
    const auto draws=timing_read(r.action);std::array<int,3> issued{};int locked=0;
    for(int i=0;i<rows;++i){
        float logp[3];rl::log_softmax(behavior.data()+3*i,3,logp);
        if(std::abs(logp[draws[i]]-lp[i])>1.e-5f)throw std::runtime_error("Duration sampling log probability differs");
        if(features[(i+1)*dur::inputs-1]>0){if(draws[i] || lp[i]!=0)throw std::runtime_error("Pending request was resampled");++locked;}
        else ++issued.at(draws[i]);
    }
    const auto collection_s=elapsed(started);
    rl::mean_std(r.advantage.get(),rows,r.advantage_stats.get(),stream);
    bool early=false;int steps=0;
    for(int epoch=0;epoch<epochs&&!early;++epoch){
        const auto perm=rl::make_permutation(rows,cudarl::rng::bits(seed,1,epoch));
        for(int first=0;first<rows;first+=batch_size){
            rl::gather_minibatch(perm,first,batch_size,dur::inputs,d.features.get(),r.action.get(),r.old_logp.get(),
                r.advantage.get(),r.target_return.get(),d.minibatch.get(),batch.action.get(),batch.old_logp.get(),
                batch.advantage.get(),batch.target_return.get(),stream);
            timing.forward(d.minibatch.get(),worlds,stream);value.forward(d.minibatch.get(),worlds,stream);
            timing_mask<<<duration_blocks,64,0,stream>>>(timing.output(),d.minibatch.get(),fixed,d.masked.get());
            zero(batch.stats.get(),batch.stats.size_bytes(),stream);
            rl::ppo_loss_grad(d.masked.get(),value.output(),worlds,3,batch.action.get(),batch.old_logp.get(),batch.advantage.get(),
                batch.target_return.get(),r.advantage_stats.get(),loss,d.grad.get(),batch.value_grad.get(),batch.row_stats.get(),batch.stats.get(),stream);
            std::array<float,rl::kPpoStats> stats{};download(stats,batch.stats.get(),stream);CUDA_CHECK_THROW(cudaStreamSynchronize(stream));
            for(float x:stats)if(!std::isfinite(x))throw std::runtime_error("Invalid duration PPO statistics");
            if(stats[3]/worlds>.015f){early=true;break;}
            if(!fixed){timing.zero_grad(stream);timing.backward(d.grad.get(),worlds,nullptr,stream);audit(timing.grads(),timing.num_params(),r,stream);}
            value.zero_grad(stream);value.backward(batch.value_grad.get(),worlds,nullptr,stream);audit(value.grads(),value.num_params(),r,stream);
            require_clear(r,ledger,stream,false);
            if(!fixed)aa.step(timing.params(),timing.grads(),stream);
            ca.step(value.params(),value.grads(),stream);++steps;
        }
    }
    for(int first=0;first<rows;first+=worlds){
        const float* f=d.features.get()+first*dur::inputs;timing.forward(f,worlds,stream);
        timing_mask<<<duration_blocks,64,0,stream>>>(timing.output(),f,fixed,d.masked.get());
        timing_kl<<<duration_blocks,64,0,stream>>>(d.behavior.get()+first*3,d.masked.get(),r.kl.get()+first);
    }
    audit(timing.params(),timing.num_params(),r,stream);audit(value.params(),value.num_params(),r,stream);
    require_clear(r,ledger,stream,false);
    const float kl=finite_mean(r,r.kl.get(),rows,stream);
    if(!steps || kl>max_kl || (fixed && (issued[0]!=rows||locked)))throw std::runtime_error("Duration update gate failed");
    if(selector.get_params()!=selector_weights)throw std::runtime_error("Frozen selector changed");
    const auto trained=timing.get_params();
    if(!fixed && trained==init)throw std::runtime_error("Duration actor did not learn");
    dur::save((dir/"chooser.duration").u8string(),selector_hash,trained);
    cudarl::checkpoint::Writer state;state.value<uint32_t>(1);state.value(fixed);
    state.value(cudarl::checkpoint::checksum(parent));state.array(trained);state.array(value.get_params());aa.save(state);ca.save(state);
    state.array(timing_read(r.lanes));state.array(timing_read(r.counts));state.array(timing_read(r.episodes));state.array(timing_read(d.clocks));
    cudarl::checkpoint::write_atomic((dir/"end-state.bin").u8string(),state.data);
    count_work(r,ledger,stream);
    const auto by_depth=timing_read(r.maneuver_decisions);std::array<int,3> depth{};
    for(const auto& item:by_depth)++depth.at(item.depth);
    std::ofstream out(dir/"training.json");out.exceptions(std::ios::badbit|std::ios::failbit);
    out<<std::setprecision(10)<<"{\"arm\":\""<<arm<<"\",\"updates\":1,\"worlds\":"<<worlds<<",\"physical_ticks\":"<<rows
       <<",\"credit_s\":19.2,\"issued_1_2_4\":["<<issued[0]<<','<<issued[1]<<','<<issued[2]<<"],\"locked_ticks\":"<<locked
       <<",\"depth_ticks\":["<<depth[0]<<','<<depth[1]<<','<<depth[2]<<"],\"actor_steps\":"<<aa.steps()<<",\"critic_steps\":"<<steps
       <<",\"kl\":"<<kl<<",\"collection_s\":"<<collection_s<<",\"move_kernel_s\":"<<physics_ms/1000
       <<",\"wall_s\":"<<elapsed(started)<<",\"clearance_stops\":"<<ledger.counts.stops-before.stops
       <<",\"attempted_motion_substeps\":"<<ledger.counts.attempted-before.attempted<<"}\n";
    return 0;
}

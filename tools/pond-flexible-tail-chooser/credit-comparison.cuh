#pragma once

// A single frozen behavior policy supplies the same on-policy observations,
// actions and outcomes to three independent first PPO updates.
template<class T>
std::vector<T> credit_download(const device_ptr<T>& buffer) {
    std::vector<T> result(buffer.size());
    buffer.copy_to_host(result.data(),result.size());
    return result;
}

double straight_probability(const float* logits) {
    float logp[actions];
    rl::log_softmax(logits,actions,logp);
    double sum=0;
    for(int a=0;a<actions;++a)if(chooser::action_rate_deg_s(a)==0)sum+=std::exp(double(logp[a]));
    return sum;
}

int credit_comparison(const fs::path& out,Rollout& roll,Batch& batch,nn::GpuMlp& actor,nn::GpuMlp& critic,
    nn::GpuAdam& aa,nn::GpuAdam& ca,const device_ptr<tail::NavigationWorld>& starts,const device_ptr<float>& gait,
    const device_ptr<float>& motor,Ledger& ledger,const RateIdentity& identity,cudaStream_t stream,Events& events,double wall) {
    const auto launch=Clock::now();
    if(!collect(roll,actor,critic,starts,gait,motor,ledger,1,stream,events,launch) || ledger.executed_decisions!=rows)
        throw std::runtime_error("Incomplete shared on-policy collection");
    CUDA_CHECK_THROW(cudaStreamSynchronize(stream));
    const auto observations=credit_download(roll.obs);
    const auto logits=credit_download(roll.logits);
    const auto sampled=credit_download(roll.action);
    const auto log_probs=credit_download(roll.old_logp);
    const auto rewards=credit_download(roll.reward),values=credit_download(roll.value);
    const auto ends=credit_download(roll.done),limits=credit_download(roll.truncated);
    const auto terminal=credit_download(roll.terminal_value),edge=credit_download(roll.final_value);
    const auto visits=credit_download(roll.maneuver_decisions);
    const auto common=rate_payload(roll,actor,critic,aa,ca,ledger,identity,stream);
    const auto common_ledger=ledger;
    std::ofstream traces(out/"on-policy.csv"),scores(out/"arms.csv");
    for(auto* f:{&traces,&scores}){f->exceptions(std::ios::badbit|std::ios::failbit);*f<<std::setprecision(10);}
    traces<<"step,lane,depth_mm,practice,in_tangent_band,tangent_entry,action,p_straight,reward,tangent_credit,value,next_value,done,truncated\n";
    for(int i=0;i<rows;++i){
        const int lane=i%worlds;
        float logp[actions];
        rl::log_softmax(&logits[i*actions],actions,logp);
        if(std::abs(logp[sampled[i]]-log_probs[i])>1.e-4f)throw std::runtime_error("Behavior log probability mismatch");
        const float next=ends[i]?(limits[i]?terminal[i]:0.f):(i+worlds<rows?values[i+worlds]:edge[lane]);
        traces<<i/worlds<<','<<lane<<','<<std::lround(-1000*tail::distant_map::depth_at(visits[i].depth))<<','
              <<int(practice_for(lane))<<','<<visits[i].entered_band<<','<<visits[i].tangent_entry<<','<<sampled[i]<<','
              <<straight_probability(&logits[i*actions])<<','<<rewards[i]<<','<<visits[i].tangent_credit<<','
              <<values[i]<<','<<next<<','<<ends[i]<<','<<limits[i]<<'\n';
    }
    traces.close();
    scores<<"arm,task,GAE_steps,entropy_coefficient,adam_steps,KL,clip_fraction,entropy,value_loss,explained_variance,"
            "p_straight_near_pre,p_straight_near_post,CPU_GPU_GAE_max_error,shared_collection_s,optimization_s\n";
    const double collection_s=elapsed(launch);
    struct Arm{const char* label;const char* task;int window;float entropy;};
    for(const auto& arm:{Arm{"short",CUDARL_CREDIT_SHORT,8,.01f},Arm{"long",CUDARL_CREDIT_LONG,24,.01f},
                         Arm{"entropy",CUDARL_CREDIT_ENTROPY,8,.03f}}) {
        if(elapsed(launch)>=wall)throw std::runtime_error("Credit comparison deadline");
        ledger=common_ledger;
        rate_restore(common,roll,actor,critic,aa,ca,ledger,identity,stream);
        if(rate_payload(roll,actor,critic,aa,ca,ledger,identity,stream)!=common)
            throw std::runtime_error("Matched pre-optimization session differs");
        auto coefficients=loss;
        coefficients.ent_coef=arm.entropy;
        const auto begin=Clock::now();
        const float kl=optimize(roll,batch,actor,critic,aa,ca,ledger,1,stream,arm.window,coefficients);
        CUDA_CHECK_THROW(cudaStreamSynchronize(stream));
        const double optimizer_s=elapsed(begin);
        if(!ledger.minibatches)throw std::runtime_error("No optimizer step completed");
        const auto used_advantage=credit_download(roll.advantage);
        std::vector<float> expected(rows),returns(rows);
        for(int t=0;t<decisions;t+=arm.window){
            const int base=t*worlds;
            const auto next=t+arm.window==decisions?edge.data():values.data()+(t+arm.window)*worlds;
            for(int lane=0;lane<worlds;++lane)
                rl::gae_one_env(arm.window,worlds,lane,rewards.data()+base,values.data()+base,ends.data()+base,
                    limits.data()+base,terminal.data()+base,next,gamma,lambda,expected.data()+base,returns.data()+base);
        }
        float max_error=0;
        int band_samples=0;
        double before=0,after=0;
        nn::CpuMlp<float> host_actor(chooser::actor_spec());
        host_actor.params()=actor.get_params();
        for(int i=0;i<rows;++i){
            max_error=std::max(max_error,std::abs(expected[i]-used_advantage[i]));
            if(!visits[i].entered_band)continue;
            host_actor.forward(&observations[i*channels],1);
            before+=straight_probability(&logits[i*actions]);
            after+=straight_probability(host_actor.output());
            ++band_samples;
        }
        if(max_error>1.e-4f || !band_samples)throw std::runtime_error("Invalid independent advantage or near-bank audit");
        ledger.completed=1;
        const auto dir=out/arm.label;
        if(!fs::create_directory(dir))throw std::runtime_error("Arm directory already exists");
        chooser::write_weights((dir/"actor.bin").u8string(),host_actor.params());
        const auto full=rate_payload(roll,actor,critic,aa,ca,ledger,identity,stream,arm.task,channels,true,arm.entropy);
        cudarl::checkpoint::write_atomic((dir/"session.bin").u8string(),full);
        scores<<arm.label<<','<<arm.task<<','<<arm.window<<','<<arm.entropy<<','<<ledger.minibatches<<','<<kl<<','
              <<ledger.clip_fraction<<','<<ledger.entropy<<','<<ledger.value_loss<<','<<ledger.explained_variance<<','
              <<before/band_samples<<','<<after/band_samples<<','<<max_error<<','<<collection_s<<','<<optimizer_s<<std::endl;
    }
    ledger=common_ledger;
    ledger.stage="shared-collection";
    ledger.wall_s=elapsed(launch);
    rate_result(out,ledger,false);
    return 0;
}

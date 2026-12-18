// A separate continuation supplies evidence for GAE, never additional PPO rows.
// At the next collection the primary world continues at its own boundary with
// fresh draws and the updated actor. No continuation states reach that world.
struct Lookahead {
    static constexpr int extra=decisions-1, count=(decisions+extra)*worlds;
    static constexpr uint32_t stream_offset=0x40000000u;
    Rollout suffix;
    device_ptr<float> rewards{count},values{count+worlds},ends{count},limits{count},terminal{count};
    device_ptr<float> advantage{rows},target{rows};

    void extend(const fs::path& dir,Rollout& main,Restricted& actor,nn::GpuMlp& critic,
                device_ptr<tail::NavigationWorld>& starts,device_ptr<float>& gait,device_ptr<float>& motor,
                const Ledger& before,int update,cudaStream_t s,Events& events,sp::CpuActor& reference){
        const auto out=dir/"continuation";
        if(!fs::create_directory(out))throw std::runtime_error("Continuation exists");
        const auto previous=read_buffer(main.lanes);
        auto clone=[&](auto& dst,const auto& src){
            CUDA_CHECK_THROW(cudaMemcpyAsync(dst.get(),src.get(),src.size_bytes(),cudaMemcpyDeviceToDevice,s));
        };
        const int empty=INT_MAX;
        suffix.first_fault.copy_from_host(&empty,1);
        zero(suffix.fault_code.get(),suffix.fault_code.size_bytes(),s);
        clone(suffix.lanes,main.lanes);clone(suffix.episodes,main.episodes);clone(suffix.counts,main.counts);
        Ledger fork=before;
        const auto clock=Clock::now();
        if(!collect(suffix,actor,critic,starts,gait,motor,fork,update,s,events,clock,inv,false,extra,stream_offset)||
           fork.executed_decisions-before.executed_decisions!=worlds*extra || fork.time_limits!=before.time_limits)
            throw std::runtime_error("Invalid continuation");
        const auto seconds=elapsed(clock);
        const auto draw=(update-1)*decisions+stream_offset;
        audit_collection(suffix,reference,inv,out,true,draw,extra);
        check_memory(out,suffix,previous,update*decisions,extra);
        const auto endpoint=read_buffer(main.final_value),entry=read_buffer(suffix.value);
        for(int i=0;i<worlds;++i)
            if(!previous[i].needs_start && endpoint[i]!=entry[i])throw std::runtime_error("Boundary value changed");
        std::ofstream timing(out/"rollout.csv");
        timing.exceptions(std::ios::failbit|std::ios::badbit);
        timing<<"worlds,decisions,first_draw,attempted_substeps,accepted_substeps,collection_s,physics_ms,observation_inference_ms\n"
              <<worlds<<','<<worlds*extra<<','<<draw<<','<<fork.executed_attempted-before.executed_attempted<<','
              <<fork.executed_accepted-before.executed_accepted<<','<<seconds<<','<<fork.gpu_physics_ms-before.gpu_physics_ms<<','
              <<fork.gpu_inference_ms-before.gpu_inference_ms<<std::endl;
    }

    void compute(const fs::path& dir,Rollout& r,cudaStream_t s){
        auto join=[&](auto& dst,auto& a,auto& b){
            copy_device(dst.get(),a.get(),rows,s);
            copy_device(dst.get()+rows,b.get(),extra*worlds,s);
        };
        join(rewards,r.reward,suffix.reward);join(values,r.value,suffix.value);
        join(ends,r.done,suffix.done);join(limits,r.truncated,suffix.truncated);
        join(terminal,r.terminal_value,suffix.terminal_value);
        copy_device(values.get()+count,suffix.final_value.get(),worlds,s);
        // Reuse native terminal and time-limit semantics for every offset.
        for(int start=0;start<rows;start+=worlds){
            rl::compute_gae(decisions,worlds,rewards.get()+start,values.get()+start,ends.get()+start,
                limits.get()+start,terminal.get()+start,values.get()+start+rows,gamma,lambda,advantage.get(),target.get(),s);
            copy_device(r.advantage.get()+start,advantage.get(),worlds,s);
            copy_device(r.target_return.get()+start,target.get(),worlds,s);
        }
        CUDA_CHECK_THROW(cudaStreamSynchronize(s));
        const auto reward=read_buffer(rewards),v=read_buffer(values),done=read_buffer(ends);
        const auto adv=read_buffer(r.advantage),ret=read_buffer(r.target_return);
        const auto action=read_buffer(r.action),later=read_buffer(suffix.action);
        const auto lp=read_buffer(r.old_logp),later_lp=read_buffer(suffix.old_logp);
        std::ofstream file(dir/"credit.csv");
        file.exceptions(std::ios::failbit|std::ios::badbit);
        file<<"lane,t,action,old_logp,reward,value,done,next_value,eligible,old_gae,rolling_gae,return\n"<<std::setprecision(9);
        for(int i=0;i<count;++i){
            const bool learn=i<rows;
            const float next=done[i]?0.f:v[i+worlds];
            if(!std::isfinite(next)||!std::isfinite(v[i])||!std::isfinite(reward[i]))
                throw std::runtime_error("Nonfinite trajectory");
            file<<i%worlds<<','<<i/worlds<<','<<(learn?action[i]:later[i-rows])<<','
                <<(learn?lp[i]:later_lp[i-rows])<<','<<reward[i]<<','<<v[i]<<','<<done[i]<<','<<next<<','<<learn;
            if(learn){
                // Independent CPU recurrence. A scored terminal cuts the trace, including across the seam.
                auto reference=[&](int end){
                    float a=0;
                    for(int k=end-worlds;k>=i;k-=worlds){
                        const float future=done[k]?0.f:v[k+worlds];
                        a=(reward[k]+gamma*future-v[k])+gamma*lambda*(done[k]?0.f:a);
                    }
                    return a;
                };
                float expected=reference(i+rows);
                if(!(std::abs(adv[i]-expected)<.0001f && std::abs(ret[i]-(v[i]+expected))<.0001f))
                    throw std::runtime_error("Overlapping GAE failed CPU parity");
                // End the shorter comparison in this swimmer's lane, too.
                const float original=reference(rows + i % worlds);
                if(i<worlds && original!=expected)throw std::runtime_error("First target changed");
                file<<','<<original<<','<<adv[i]<<','<<ret[i];
            }else file<<",,,";
            file<<'\n';
        }
        file.close();
    }
};

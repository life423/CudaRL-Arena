// Opt-in continuation of the frozen-feature split actor. This is one row of
// the existing turn readout, with no change to inference or to the action set.
namespace straight {
constexpr int width=sp::speeds+sp::turns, zero_rate=sp::speeds+sp::turns/2;
constexpr int n=sp::features+1, offset=zero_rate*sp::features, bias=width*sp::features+zero_rate;
constexpr int collections=4;
constexpr float inv=2.f, lr=.008f;

std::vector<float> row(const std::vector<float>& x){
    if(x.size()!=width*n)throw std::runtime_error("Wrong split layer size");
    std::vector<float> p(x.begin()+offset,x.begin()+offset+sp::features);
    p.push_back(x[bias]);return p;
}
struct Restricted : Actor {
    device_ptr<float> theta{n},gradient{n};
    explicit Restricted(const sp::Model& initial):Actor(true,initial.parent){
        head.set_params(initial.weights);
        const auto p=row(initial.weights);theta.copy_from_host(p.data(),n);
    }
    int num_params()const{return n;}
    float* params(){return theta.get();}
    float* grads(){return gradient.get();}
    void forward(const float* input,int count,cudaStream_t s){
        copy_device(head.params()+offset,theta.get(),sp::features,s);
        copy_device(head.params()+bias,theta.get()+sp::features,1,s);
        Actor::forward(input,count,s);
    }
    void backward(const float* g,int count,std::nullptr_t,cudaStream_t s){
        // Actor::backward accumulates the full joint PPO derivative over tiles.
        // Copy the running row, including the gradient of all three speed pairs.
        Actor::backward(g,count,nullptr,s);
        copy_device(gradient.get(),head.grads()+offset,sp::features,s);
        copy_device(gradient.get()+sp::features,head.grads()+bias,1,s);
    }
};
void load_saved(const char* path,uint64_t binding,nn::GpuMlp& critic,nn::GpuAdam& aa,nn::GpuAdam& ca){
    const auto bytes=cp::read(path);cp::Reader in{bytes};
    if(in.value<uint32_t>()!=sp::magic||in.value<uint32_t>()!=1||in.value<uint64_t>()!=binding||
        in.value<int>()!=2||in.value<uint32_t>()!=seed||in.value<float>()!=gamma||
        in.value<float>()!=lambda||in.value<float>()!=inv)throw std::runtime_error("Split step two binding mismatch");
    critic.set_params(in.array<float>(critic.num_params()));
    const auto cfg=in.value<nn::AdamConfig>();const int age=in.value<int>();
    cp::Writer selected;selected.value(cfg);selected.value(age);
    for(int j=0;j<2;++j)selected.array(row(in.array<float>(width*n)));
    cp::Reader active{selected.data};aa.load(active);active.finish();
    ca.load(in);
    ca.set_fresh_column(channels,32,in.value<int>(),3,32);
    ca.set_secondary_fresh_column(channels,32,in.value<int>(),channels-35,35);
    in.finish();
    if(age!=2||ca.steps()!=10070||ca.fresh_steps()!=4694||ca.fresh_steps(1)!=99||
       cfg.lr!=.0003f||ca.config().lr!=.001f)throw std::runtime_error("Unexpected optimizer state");
    aa.set_learning_rate(lr);
}
void signals(const fs::path& dir,Rollout& r){
    const auto logits=read_buffer(r.logits),obs=read_buffer(r.obs),adv=read_buffer(r.advantage);
    const auto draws=read_buffer(r.action),hits=read_buffer(r.region_hits);
    const auto done=read_buffer(r.done),tr=read_buffer(r.truncated),rew=read_buffer(r.reward),stats=read_buffer(r.advantage_stats);
    std::ofstream file(dir/"signal.csv");file.exceptions(std::ios::badbit|std::ios::failbit);
    file<<"lane,t,group,depth,action,greedy,p_straight,reward,adv,adv_norm,done,truncated,near_right,near_ahead,near_left,far_right,far_ahead,far_left,current_novelty,region_hits\n"<<std::setprecision(9);
    for(int i=0;i<rows;++i){
        const int lane=i%worlds;
        const auto* x=logits.data()+i*actions;
        const auto* input=obs.data()+i*channels;
        const auto group=practice_for(lane);
        const auto name=group==Practice::Interior?"interior":group==Practice::Moving?"moving":"tangent";
        float logp[actions];rl::log_softmax(x,actions,logp);
        const auto prob=std::exp(logp[2])+std::exp(logp[7])+std::exp(logp[12]);
        file<<lane<<','<<i/worlds<<','<<name<<','<<std::lround(-1000*tail::distant_map::depth_at(practice_depth_index(lane)))<<','
            <<draws[i]<<','<<(std::max_element(x,x+actions)-x)<<','<<prob<<','<<rew[i]<<','<<adv[i]<<','
            <<(adv[i]-stats[0])/(stats[1]+1.e-8f)<<','<<done[i]<<','<<tr[i];
        for(int j=18;j<24;++j)file<<','<<input[j];
        file<<','<<input[29]<<','<<hits[i]<<'\n';
    }
    file.close();
}
// Compare the actual saved per-world clock and visit bitset on both sides of
// every collection. A genuine scored terminal is the only legal restart.
void check_memory(const fs::path& dir,Rollout& r,const std::vector<Lane>& previous,int first_draw,int length=decisions){
    const auto next=read_buffer(r.lanes);
    const auto ends=read_buffer(r.done),limits=read_buffer(r.truncated);
    const auto episodes=read_buffer(r.episodes);
    const auto observations=read_buffer(r.obs);
    std::ofstream file(dir/"memory.csv");
    file.exceptions(std::ios::failbit|std::ios::badbit);
    file<<"lane,before_generation,after_generation,before_ended,after_ended,terminals,before_decisions,after_decisions,before_visits,after_visits,ahead80,ahead240,ahead_either,sector_ahead\n";
    for(int i=0;i<worlds;++i){
        const auto& a=previous[i];const auto& b=next[i];
        int terminals=0,age=a.needs_start?0:a.state.decision_count,near_count=0,far_count=0,either=0,sector=0;
        for(int t=0;t<length;++t){
            const int k=t*worlds+i;const auto* x=observations.data()+k*channels;
            const bool front=x[19]>std::max(x[18],x[20]),distant=x[22]>std::max(x[21],x[23]);
            near_count+=front;far_count+=distant;either+=front||distant;sector+=x[33]>std::max(x[32],x[34]);
            if(limits[k]!=0||!(ends[k]==0||ends[k]==1))throw std::runtime_error("Unexpected memory truncation");
            ++age;
            if(ends[k]){++terminals;if(t+1<length)age=0;}
        }
        if(b.episode!=a.episode+int(a.needs_start)+terminals-int(b.needs_start)||
           b.state.decision_count!=age||episodes[i].decisions!=first_draw+length||
           b.needs_start!=(ends[(length-1)*worlds+i]!=0))throw std::runtime_error("World continuity failed");
        int visited=0;
        for(size_t j=0;j<sizeof(b.state.visited)/sizeof(uint64_t);++j){
            auto word=b.state.visited[j];
            if(a.episode==b.episode&&(a.state.visited[j]&~word))throw std::runtime_error("Visit history lost");
            while(word){++visited;word&=word-1;}
        }
        if(visited!=b.state.visits)throw std::runtime_error("Visit count mismatch");
        file<<i<<','<<a.episode<<','<<b.episode<<','<<a.needs_start<<','<<b.needs_start<<','<<terminals<<','
            <<a.state.decision_count<<','<<b.state.decision_count<<','<<a.state.visits<<','<<visited<<','
            <<near_count<<','<<far_count<<','<<either<<','<<sector<<'\n';
    }
    file.close();
}
#include "overlap-credit.cuh"
int run(const fs::path& out,const char* actor_path,const char* optimizer_path,const char* task,
        Rollout& r,nn::GpuMlp& original,nn::GpuMlp& shell_value,nn::GpuAdam& inherited,nn::GpuAdam& shell_adam,
        Ledger& ledger,const RateIdentity& id,cudaStream_t s,device_ptr<tail::NavigationWorld>& starts,
        device_ptr<float>& gait,device_ptr<float>& motor,Batch& batch,Events& events,bool persistent,bool overlap){
    const int inherited_batches=overlap?13:persistent?6:2, history_batches=persistent&&!overlap?7:0;
    std::unique_ptr<Lookahead> future;
    if(overlap)future=std::make_unique<Lookahead>();
    const auto initial=sp::load(actor_path,id.motor,tail::distant_map::identity,tail::dual_forecast::identity);
    if(!initial.independent||initial.parent!=original.get_params())throw std::runtime_error("Frozen parent mismatch");
    for(const auto& lane:read_buffer(r.counts)){
        uint64_t used=0;for(auto k:lane.samples)used+=k;
        if(used!=inherited_batches*decisions)throw std::runtime_error("Unexpected starting draw");
    }
    Restricted actor(initial);
    nn::GpuMlp critic({{channels,32,1},{nn::Activation::Tanh,nn::Activation::Identity}},worlds,seed+1);
    nn::AdamConfig ac,cc;ac.max_grad_norm=cc.max_grad_norm=1;cc.lr=.001f;
    nn::GpuAdam aa(n,ac),ca(critic.num_params(),cc);
    load_saved(optimizer_path,cp::checksum(cp::read(actor_path)),critic,aa,ca);
    auto save=[&](int k){
        auto m=actor.model();
        if(!m.independent||m.parent!=initial.parent||row(m.weights)!=read_buffer(actor.theta))
            throw std::runtime_error("Actor packing mismatch");
        for(int i=0;i<n*width;++i)if(i!=bias&&(i<offset||i>=offset+sp::features)&&m.weights[i]!=initial.weights[i])
            throw std::runtime_error("Frozen score changed");
        const auto path=(out/("actor-"+std::to_string(k)+".bin")).string();
        sp::save(path,m,id.motor,tail::distant_map::identity,tail::dual_forecast::identity);
        auto data=cp::read(path);
        if(!k&&data!=cp::read(actor_path))throw std::runtime_error("Step zero differs");
        return cp::checksum(data);
    };
    save(0);
    if(!permit_next(0))return 0;
    std::ofstream log(out/"optimizer.csv");log.exceptions(std::ios::failbit|std::ios::badbit);
    log<<"step,batch,pass,actor_age,critic_age,exact_kl,row_l2_change,greedy_straight,mean_p_straight\n"<<std::setprecision(10);
    const auto first=row(initial.weights);
    bool running=true;
    for(int wave=1;wave<=history_batches+collections&&running;++wave){
        const int update=inherited_batches+wave,draw=(update-1)*decisions;
        const int b=wave-history_batches;
        const fs::path dir=out/(b>0?"batch-"+std::to_string(b):"history-"+std::to_string(wave));
        if(!fs::create_directory(dir))throw std::runtime_error("Batch already exists");
        const auto before=ledger;
        const auto previous=persistent?read_buffer(r.lanes):std::vector<Lane>{};
        const auto clock=Clock::now();
        if(!collect(r,actor,critic,starts,gait,motor,ledger,update,s,events,clock,inv,false)||
           ledger.executed_decisions-before.executed_decisions!=rows)throw std::runtime_error("Incomplete rollout");
        const double seconds=elapsed(clock);
        sp::CpuActor reference(actor.model());
        audit_collection(r,reference,inv,dir,true,draw);
        if(persistent){
            if(before.time_limits!=ledger.time_limits)throw std::runtime_error("Unexpected practice reset");
            check_memory(dir,r,previous,draw);
        }
        // The legacy envelope owns the worlds and its unmodified legacy networks.
        // Only the separate split actor and optimizer files are active for PPO.
        auto carrier=ledger;
        carrier.actor_steps=inherited.steps();carrier.critic_steps=shell_adam.steps();
        const auto world=rate_payload(r,original,shell_value,inherited,shell_adam,carrier,id,s,task);
        cp::write_atomic((dir/"worlds.bin").string(),world);
        const auto world_id=cp::checksum(world);
        std::ofstream timing(dir/"rollout.csv");timing.exceptions(std::ios::failbit|std::ios::badbit);
        timing<<"worlds,decisions,first_draw,attempted_substeps,accepted_substeps,collection_s,physics_ms,observation_inference_ms\n"
              <<worlds<<','<<rows<<','<<draw<<','<<ledger.executed_attempted-before.executed_attempted<<','
              <<ledger.executed_accepted-before.executed_accepted<<','<<seconds<<','<<ledger.gpu_physics_ms-before.gpu_physics_ms<<','
              <<ledger.gpu_inference_ms-before.gpu_inference_ms<<std::endl;
        if(overlap)future->extend(dir,r,actor,critic,starts,gait,motor,ledger,update,s,events,reference);
        if(!permit_next(-wave))break;
        if(b<=0)continue; // Only fresh on-policy decisions below enter PPO.
        auto checkpoint=[&](int pass){
            const int k=(b-1)*epochs+pass;
            std::vector<float> scores(rows*actions);
            for(int i=0;i<rows;i+=batch_size){
                actor.forward(r.obs.get()+i*channels,batch_size,s);
                const auto p=policy_logits(actor.output(),batch.temperature_logits.get(),batch_size*actions,inv,s);
                exact_kl<<<(batch_size+math_threads-1)/math_threads,math_threads,0,s>>>(r.logits.get()+i*actions,p,r.kl.get()+i,batch_size);
                check_launch();
                CUDA_CHECK_THROW(cudaMemcpyAsync(scores.data()+i*actions,p,batch_size*actions*sizeof(float),cudaMemcpyDeviceToHost,s));
            }
            const float kl=finite_mean(r,r.kl.get(),rows,s);
            if(!std::isfinite(kl)||kl>max_kl||aa.steps()!=2+k||ca.steps()!=10070+k)throw std::runtime_error("KL or step guard");
            if(pass==1)signals(dir,r);
            int greedy=0;double mean_p=0;
            for(int i=0;i<rows;++i){
                float lp[actions];auto* x=scores.data()+i*actions;
                rl::log_softmax(x,actions,lp);
                greedy+=((std::max_element(x,x+actions)-x)%5)==2;
                mean_p+=std::exp(lp[2])+std::exp(lp[7])+std::exp(lp[12]);
            }
            const auto actor_id=save(k);
            const auto current=read_buffer(actor.theta);
            double norm=0;for(int i=0;i<n;++i){double dx=current[i]-first[i];norm+=dx*dx;}
            cp::Writer ck;ck.value<uint32_t>(0x31524353);ck.value<uint32_t>(1);
            ck.value(actor_id);ck.value(world_id);ck.value(update);ck.value(pass);
            ck.value(seed);ck.value(gamma);ck.value(lambda);ck.value(inv);ck.array(critic.get_params());
            aa.save(ck);ca.save(ck);ck.value(ca.fresh_steps());ck.value(ca.fresh_steps(1));
            cp::write_atomic((out/("optimizer-"+std::to_string(k)+".bin")).string(),ck.data);
            log<<k<<','<<b<<','<<pass<<','<<aa.steps()<<','<<ca.steps()<<','<<kl<<','<<std::sqrt(norm)<<','<<greedy<<','<<mean_p/rows<<std::endl;
            running=permit_next(k);
            return running;
        };
        std::function<void()> targets;
        if(overlap)targets=[&]{future->compute(dir,r,s);};
        optimize(r,batch,actor,critic,aa,ca,ledger,update,s,decisions,loss,checkpoint,inv,true,targets);
        if(running && ledger.executed_actor_steps!=b*epochs)throw std::runtime_error("Unexpected early exit");
    }
    std::cout<<"CLOSED "<<ledger.executed_actor_steps<<" "<<ledger.executed_critic_steps<<" "<<ledger.executed_decisions<<std::endl;
    return 0;
}
} // namespace straight

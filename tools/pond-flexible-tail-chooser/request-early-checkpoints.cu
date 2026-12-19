// Experimental standalone entry point using the standard collector and optimizer.
#define main original_chooser_entry_point
#include "train.cu"
#undef main

namespace {
namespace cp=cudarl::checkpoint;
template<class T> std::vector<T> read_buffer(const device_ptr<T>& p){
    std::vector<T> result(p.size());p.copy_to_host(result.data(),result.size());return result;
}
struct ReferenceRow {int action;float reward,probability,advantage;};

void verify_rollout(Rollout& r,cudaStream_t s,const fs::path& reference,const fs::path& output){
    rl::compute_gae(decisions,worlds,r.reward.get(),r.value.get(),r.done.get(),r.truncated.get(),
        r.terminal_value.get(),r.final_value.get(),gamma,lambda,r.advantage.get(),r.target_return.get(),s);
    CUDA_CHECK_THROW(cudaStreamSynchronize(s));
    const auto a=read_buffer(r.action);const auto g=read_buffer(r.advantage),rw=read_buffer(r.reward),lp=read_buffer(r.old_logp);
    static_assert(sizeof(ReferenceRow)==16);
    std::ifstream in(reference,std::ios::binary);std::vector<ReferenceRow> expected(rows);
    if(!in.read(reinterpret_cast<char*>(expected.data()),sizeof(ReferenceRow)*rows)||in.peek()!=EOF)
        throw std::runtime_error("Wrong reference size");
    for(int i=0;i<rows;++i){
        const auto& e=expected[i];
        if(a[i]!=e.action||!(std::abs(rw[i]-e.reward)<1e-5f&&std::abs(std::exp(lp[i])-e.probability)<1e-5f
            &&std::abs(g[i]-e.advantage)<1e-5f))throw std::runtime_error("Archived on-policy rollout mismatch at "+std::to_string(i));
    }
    cp::Writer saved;saved.value<uint32_t>(1);saved.value(worlds);saved.value(decisions);
    saved.array(read_buffer(r.obs));saved.array(a);saved.array(lp);saved.array(read_buffer(r.logits));saved.array(g);
    saved.array(read_buffer(r.target_return));saved.array(read_buffer(r.value));saved.array(rw);
    saved.array(read_buffer(r.done));saved.array(read_buffer(r.truncated));saved.array(read_buffer(r.terminal_value));saved.array(read_buffer(r.final_value));
    cp::write_atomic((output/"rollout.bin").string(),saved.data);
}
bool permit_next(int step){
    std::cout<<"SCREEN "<<step<<std::endl;
    std::string instruction;
    if(!std::getline(std::cin,instruction))throw std::runtime_error("Screen controller disconnected");
    if(instruction=="stop "+std::to_string(step))return false;
    if(instruction!="continue "+std::to_string(step))throw std::runtime_error("Missing matching screen decision");
    return true;
}
void restore_partial(const fs::path& file,nn::GpuMlp& actor,nn::GpuMlp& critic,nn::GpuAdam& aa,nn::GpuAdam& ca){
    auto bytes=cp::read(file.string());cp::Reader in{bytes};
    if(in.value<uint32_t>()!=1||in.value<int>()!=1||in.value<uint32_t>()!=seed||in.value<float>()!=gamma||in.value<float>()!=lambda)
        throw std::runtime_error("Incompatible one-step checkpoint");
    actor.set_params(in.array<float>(actor.num_params()));critic.set_params(in.array<float>(critic.num_params()));
    aa.load(in);ca.load(in);
    for(auto adam:{&aa,&ca}){
        adam->set_fresh_column(channels,32,in.value<int>(),3,32);
        adam->set_secondary_fresh_column(channels,32,in.value<int>(),channels-35,35);
    }
    in.finish();
}
template<class Reference>
void audit_collection(Rollout& r,Reference& reference,float inv,const fs::path& output,bool report_sequences,
                      uint32_t first_draw=decisions,int length=decisions){
    if(length<1||length>decisions)throw std::runtime_error("Invalid audit length");
    const int samples=length*worlds;
    auto logits=read_buffer(r.logits),obs=read_buffer(r.obs),lp=read_buffer(r.old_logp);
    auto draws=read_buffer(r.action);
    auto done=read_buffer(r.done),rew=read_buffer(r.reward);
    auto truncated=read_buffer(r.truncated);
    int adjacent=0,held=0,continued=0,reversed=0,straightened=0,turning=0;
    double entropy=0,rewards=0;int terminals=0;float error=0;
    for(int t=0;t<length;++t){
        reference.forward(obs.data()+t*worlds*channels,worlds);
        for(int lane=0;lane<worlds;++lane){
            const int i=t*worlds+lane;float p[actions];
            for(int j=0;j<actions;++j)error=std::max(error,std::abs(reference.output()[lane*actions+j]*inv-logits[i*actions+j]));
            rl::log_softmax(logits.data()+i*actions,actions,p);
            if(rl::sample_action(p,actions,cudarl::rng::uniform(seed,first_draw+t,lane),false)!=draws[i]||
               std::abs(p[draws[i]]-lp[i])>.00001f)throw std::runtime_error("Behavior distribution mismatch");
            for(float x:p)entropy-=std::exp(x)*x;
            rewards+=rew[i];terminals+=done[i]!=0;
            if(t && !done[i-worlds] && !truncated[i-worlds]){
                const int prev=draws[i-worlds],current=draws[i];
                const float prior_rate=chooser::action_rate_deg_s(prev);
                const float rate=chooser::action_rate_deg_s(current);
                ++adjacent;
                held+=prev==current;
                if(prior_rate!=0){
                    ++turning;
                    continued+=prior_rate*rate>0;
                    reversed+=prior_rate*rate<0;
                    straightened+=rate==0;
                }
            }
        }
    }
    if(error>.0001f)throw std::runtime_error("Temperature logits mismatch");
    std::ofstream out(output/"collection.csv");out<<"rows,entropy,mean_reward,endings,max_logit_error\n"
        <<samples<<','<<entropy/samples<<','<<rewards/samples<<','<<terminals<<','<<error<<'\n';
    if(report_sequences){
        std::ofstream pairs(output/"pairs.csv");
        pairs.exceptions(std::ios::badbit|std::ios::failbit);
        pairs<<"adjacent,repeated,after_turn,continued_sign,reversed,straightened\n"
             <<adjacent<<','<<held<<','<<turning<<','<<continued<<','<<reversed<<','<<straightened<<'\n';
    }
}
#ifndef CUDARL_SPLIT_TRAINER
void audit_sampled_batch(Rollout& r,nn::GpuMlp& actor,float inv,const fs::path& output,bool report_sequences){
    nn::CpuMlp<float> reference(chooser::actor_spec());reference.params()=actor.get_params();
    audit_collection(r,reference,inv,output,report_sequences);
}
int experiment(int argc,char** argv){
#ifdef CUDARL_ROLLOUT_PROFILE
    if(argc!=10)throw std::runtime_error("Expected gait motor starts session optimizer fresh-directory task-id temperature waves");
    const bool paired=true;
#else
    const bool include_approaches=argc==11 && std::string(argv[9])=="--approach-credit";
    const bool full_rollout=include_approaches || (argc==10 && std::string(argv[9])=="--full-rollout");
    const bool paired=argc==9 || full_rollout;
    if(!paired&&argc!=8)throw std::runtime_error("Expected gait motor starts session reference-or-partial fresh-directory archived-task [temperature [--full-rollout]]");
#endif
    const float inv=paired?1.f/std::stof(argv[8]):1.f;
    if(inv!=1.f&&inv!=2.f)throw std::runtime_error("Unexpected temperature");
    static_assert(worlds==1024&&decisions==24&&channels==65&&macro_controls==40);
    const fs::path output=argv[6];if(!fs::create_directory(output))throw std::runtime_error("Output exists");
    const auto source=cp::read(argv[4]);
    const auto fitted=tail::read_navigation_weights(argv[1],tail::NavigationMode::Gait);
    const auto model=tail::steering::read_model(argv[2]);auto packed=model.weights;
    packed.insert(packed.end(),model.frozen_skip.begin(),model.frozen_skip.end());
    const auto poses=depth_practice_starts(tail::read_navigation_worlds(argv[3]));
    const auto checksum=[](const char* f){return cp::checksum(cp::read(f));};
    RateIdentity id{checksum(argv[1]),checksum(argv[2]),checksum(argv[3]),model.kind,{}};
    id.config.study=tail::steering::Study::Rate;id.config.material=model.material;
    Stream stream;const auto s=stream.value;bind_rate_runtime(id);
    device_ptr<tail::NavigationWorld> starts(poses.size());starts.copy_from_host(poses.data(),poses.size());
    device_ptr<float> gait(fitted.size()),offset(packed.size());gait.copy_from_host(fitted.data(),fitted.size());offset.copy_from_host(packed.data(),packed.size());
    Rollout r;Ledger ledger;ledger.bank_curriculum=true;Batch batch;Events events;
    const int empty=INT_MAX;r.first_fault.copy_from_host(&empty,1);zero(r.fault_code.get(),r.fault_code.size_bytes(),s);
    nn::GpuMlp actor(chooser::actor_spec(),batch_size,seed),critic({{channels,32,1},{nn::Activation::Tanh,nn::Activation::Identity}},batch_size,seed+1);
    nn::AdamConfig ac,cc;ac.lr=.0003f;cc.lr=.001f;ac.max_grad_norm=cc.max_grad_norm=1;
    nn::GpuAdam aa(actor.num_params(),ac),ca(critic.num_params(),cc);
    rate_restore(source,r,actor,critic,aa,ca,ledger,id,s,argv[7]);
    if(ledger.completed!=0||rate_payload(r,actor,critic,aa,ca,ledger,id,s,argv[7])!=source)
        throw std::runtime_error("Full pre-update state failed round trip");
    if(paired){restore_partial(argv[5],actor,critic,aa,ca);++ledger.actor_steps;++ledger.critic_steps;}
#ifdef CUDARL_ROLLOUT_PROFILE
    events.waves=std::stoi(argv[9]);
    if(events.waves<1||events.waves>decisions)throw std::runtime_error("Expected 1 to 24 waves");
    events.profile.exceptions(std::ios::badbit|std::ios::failbit);
    events.profile.open(output/"waves.csv");
    events.profile<<"wave,attempted_total,accepted_total,start_ms,observe_ms,policy_ms,move_ms,timeout_observe_ms,bootstrap_ms,wall_less_gpu_ms,wall_ms"<<std::endl;
    const auto begin=Clock::now();
    const int n=events.waves*worlds;
    if(!collect(r,actor,critic,starts,gait,offset,ledger,2,s,events,begin,inv)||ledger.executed_decisions!=n)
        throw std::runtime_error("Incomplete frozen collection");
    const double wall=elapsed(begin);
#ifdef CUDARL_PREFETCH_CLEARANCE
    uint64_t drafted=0;
    for(int x:read_buffer(r.drafts))drafted+=x;
    std::cout<<"scratch_substeps="<<drafted<<std::endl;
#endif
#ifdef CUDARL_CLEARANCE_COUNTS
    static_assert(worlds==1024);
    std::vector<tail::ClearanceCounts> totals(2*worlds);
    CUDA_CHECK_THROW(cudaMemcpyFromSymbol(totals.data(),tail::query_counts,totals.size()*sizeof(tail::ClearanceCounts)));
    std::ofstream count_log(output/"queries.csv");
    count_log.exceptions(std::ios::badbit|std::ios::failbit);
    count_log<<"band,lane,queries,refined,footprints,proofs,visits,exhausted\n";
    for(int i=0;i<2*worlds;++i){
        const auto& x=totals[i];
        count_log<<i/worlds<<','<<i%worlds<<','<<x.queries<<','<<x.refined<<','<<x.footprints<<','
                 <<x.proofs<<','<<x.visits<<','<<x.exhausted<<'\n';
    }
#endif
    if(ledger.executed_actor_steps||ledger.executed_critic_steps)throw std::runtime_error("Unexpected optimizer step");
    cp::Writer trace;
    const auto save=[&](const auto& buffer,int size) {
        using T=std::remove_const_t<std::remove_pointer_t<decltype(buffer.get())>>;
        std::vector<T> values(size);
        buffer.copy_to_host(values.data(),values.size());
        trace.array(values);
    };
    save(r.obs,n*channels);save(r.logits,n*actions);save(r.action,n);save(r.old_logp,n);
    save(r.value,n);save(r.reward,n);save(r.done,n);save(r.truncated,n);save(r.terminal_value,n);
    save(r.region_hits,n);
    if(n==rows){
        save(r.final_obs,worlds*channels);save(r.final_value,worlds);
        audit_sampled_batch(r,actor,inv,output,true);
    }
    cp::write_atomic((output/"trace.bin").string(),trace.data);
    cp::write_atomic((output/"post.bin").string(),rate_payload(r,actor,critic,aa,ca,ledger,id,s,argv[7]));
    std::cout<<std::setprecision(9)<<"decisions="<<n<<" optimizer_steps=0 collection_s="<<wall
             <<" decisions_per_second="<<n/wall<<" audit_and_write_s="<<elapsed(begin)-wall<<std::endl;
    return 0;
#else
    chooser::write_weights((output/"actor-0.bin").string(),actor.get_params());
    if(!permit_next(0))return 0;
    const auto start=Clock::now();
    const int update=paired?2:1;
    if(!collect(r,actor,critic,starts,gait,offset,ledger,update,s,events,start,inv,include_approaches)||ledger.executed_decisions!=rows)
        throw std::runtime_error("Incomplete training rollout");
    if(paired)audit_sampled_batch(r,actor,inv,output,full_rollout);else verify_rollout(r,s,argv[5],output);
    if(full_rollout){
        std::ofstream timing(output/"rollout.csv");
        timing.exceptions(std::ios::badbit|std::ios::failbit);
        timing<<"worlds,decisions_per_world,decisions,attempted_substeps,accepted_substeps,gpu_physics_ms,gpu_observation_inference_ms\n"
              <<worlds<<','<<decisions<<','<<ledger.executed_decisions<<','<<ledger.executed_attempted<<','
              <<ledger.executed_accepted<<','<<ledger.gpu_physics_ms<<','<<ledger.gpu_inference_ms<<'\n';
    }
    const auto post=rate_payload(r,actor,critic,aa,ca,ledger,id,s,argv[7]);
    if(include_approaches){
        const fs::path baseline=argv[10];
        if(post!=cp::read((baseline/"post.bin").string()))throw std::runtime_error("Matched pre-optimizer state diverged");
        auto raw=cp::read((baseline/"trace.bin").string());
        cp::Reader expected{raw};
        const auto match=[&](const auto& buf) {
            const auto actual=read_buffer(buf);
            using T=typename std::decay_t<decltype(actual)>::value_type;
            const auto saved=expected.array<T>(actual.size());
            if(saved.size()!=actual.size() || std::memcmp(saved.data(),actual.data(),buf.size_bytes())!=0)
                throw std::runtime_error("Paired rollout mismatch outside reward");
        };
        match(r.obs);match(r.logits);match(r.action);match(r.old_logp);match(r.value);
        const auto old_rewards=expected.array<float>(rows);
        if(old_rewards.size()!=rows)throw std::runtime_error("Incomplete paired rewards");
        match(r.done);match(r.truncated);match(r.terminal_value);match(r.region_hits);
        match(r.final_obs);match(r.final_value);expected.finish();
        const auto rewards=read_buffer(r.reward);
        const auto info=read_buffer(r.maneuver_decisions);
        std::ofstream report(output/"exposure.csv");
        report.exceptions(std::ios::badbit|std::ios::failbit);
        report<<"group,depth_index,decisions,in_band,credited,credit\n";
        int additional=0;
        for(auto group:{Practice::Moving,Practice::Tangent,Practice::Interior}){
            for(int depth=0;depth<3;++depth){
                int n=0,entries=0,paid=0;
                double total=0;
                for(int i=0;i<rows;++i){
                    const auto& d=info[i];
                    if(practice_for(i%worlds)!=group||d.depth!=depth)continue;
                    ++n;entries+=d.entered_band;paid+=d.tangent_credit>0;total+=d.tangent_credit;
                    // Regional credit is added after the contour component.
                    // The changed order relative to the archived sum can round once.
                    const float extra=group==Practice::Moving?d.tangent_credit:0.f;
                    if(!(extra>0 ? std::abs(rewards[i]-old_rewards[i]-extra)<1.e-6f :
                                     rewards[i]==old_rewards[i]))
                        throw std::runtime_error("Unexpected reward difference");
                    if(!(d.tangent_credit>=0 && d.tangent_credit<=.128001f))
                        throw std::runtime_error("Invalid contour credit");
                }
                if(group==Practice::Interior && paid)throw std::runtime_error("Unexpected interior credit");
                if(group==Practice::Moving)additional+=paid;
                report<<(group==Practice::Moving?"moving":group==Practice::Tangent?"tangent":"interior")
                    <<','<<depth<<','<<n<<','<<entries<<','<<paid<<','<<std::setprecision(12)<<total<<'\n';
            }
        }
        if(!additional)throw std::runtime_error("No eligible approach samples");
    }
    cp::write_atomic((output/"post-collection.bin").string(),post);
    std::ofstream log(output/"optimizer.csv");log.exceptions(std::ios::badbit|std::ios::failbit);
    log<<"step,epoch,actor_adam_steps,critic_adam_steps,exact_kl\n";
    const auto checkpoint=[&](int step){
        // Preserve the same whole-batch KL limit even for a partial update.
        for(int i=0;i<rows;i+=batch_size){
            actor.forward(r.obs.get()+i*channels,batch_size,s);
            const auto logits=policy_logits(actor.output(),batch.temperature_logits.get(),batch_size*actions,inv,s);
            exact_kl<<<(batch_size+math_threads-1)/math_threads,math_threads,0,s>>>(
                r.logits.get()+i*actions,logits,r.kl.get()+i,batch_size);check_launch();
        }
        const float kl=finite_mean(r,r.kl.get(),rows,s);
        if(kl>max_kl||step!=ledger.executed_actor_steps||step!=ledger.executed_critic_steps)
            throw std::runtime_error("Minibatch numerical or counter gate failed");
        const auto label=std::to_string(step);
        // World state and immutable rollout are shared by every partial checkpoint.
        cp::Writer ck;ck.value<uint32_t>(1);ck.value(step);ck.value(seed);ck.value(gamma);ck.value(lambda);
        ck.array(actor.get_params());ck.array(critic.get_params());aa.save(ck);ca.save(ck);
        for(const auto* adam:{&aa,&ca}){ck.value(adam->fresh_steps());ck.value(adam->fresh_steps(1));}
        cp::write_atomic((output/("optimizer-"+label+".bin")).string(),ck.data);
        chooser::write_weights((output/("actor-"+label+".bin")).string(),actor.get_params());
        const int epoch=full_rollout?step:1+(step-1)/(rows/batch_size);
        log<<std::setprecision(10)<<step<<','<<epoch<<','<<aa.steps()<<','<<ca.steps()<<','<<kl<<std::endl;
        return permit_next(step);
    };
    const float kl=optimize(r,batch,actor,critic,aa,ca,ledger,update,s,decisions,loss,checkpoint,inv,full_rollout);
    std::cout<<"CLOSED "<<ledger.executed_actor_steps<<" "<<ledger.executed_critic_steps<<" "<<kl<<std::endl;
    return 0;
#endif
}
#endif
}
#ifndef CUDARL_SPLIT_TRAINER
int main(int argc,char** argv){try{return experiment(argc,argv);}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
#endif

// Single-chooser, joint-vs-factorized output comparison.
#define CUDARL_SPLIT_TRAINER 1
#include "request-early-checkpoints.cu"
#include "split-chooser.h"
#include <memory>

namespace {
namespace sp=cudarl::split;
static_assert(worlds==1024 && decisions==24 && channels==sp::inputs && actions==sp::pairs &&
              macro_controls==40 && chooser::default_observation_mode==6);

__global__ void combine_scores(bool split,const float* base,const float* change,float* joint,int n){
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    sp::compose(split,base+i*actions,change+i*sp::width(split),joint+i*actions);
}
__global__ void head_derivative(bool split,const float* joint,float* grad,int n){
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n)sp::pullback(split,joint+i*actions,grad+i*sp::width(split));
}

// Use a single shared feature vector. Only the new readout participates in
// actor Adam. Zero initialization and fresh moments apply to both arms.
struct Actor {
    bool split;
    nn::GpuMlp trunk,prior,head;
    device_ptr<float> scores{worlds*actions},dy;
    Actor(bool independent,const std::vector<float>& parent):
        split(independent),trunk(sp::trunk_spec(),worlds,seed),
        prior(sp::readout(actions),worlds,seed),head(sp::readout(sp::width(split)),worlds,seed),
        dy(worlds*sp::width(split)){
        chooser::validate_weights(parent);
        const auto mid=parent.begin()+trunk.num_params();
        trunk.set_params(std::vector<float>(parent.begin(),mid));
        prior.set_params(std::vector<float>(mid,parent.end()));
        head.set_params(std::vector<float>(head.num_params(),0.f));
    }
    void forward(const float* input,int n,cudaStream_t stream){
        trunk.forward(input,n,stream);
        prior.forward(trunk.output(),n,stream);
        head.forward(trunk.output(),n,stream);
        combine_scores<<<(n+127)/128,128,0,stream>>>(split,prior.output(),head.output(),scores.get(),n);
        check_launch();
    }
    void backward(const float* joint,int n,std::nullptr_t,cudaStream_t stream){
        head_derivative<<<(n+127)/128,128,0,stream>>>(split,joint,dy.get(),n);check_launch();
        head.backward(dy.get(),n,nullptr,stream);
    }
    void zero_grad(cudaStream_t stream){head.zero_grad(stream);}
    int num_params() const{return head.num_params();}
    float* params(){return head.params();}
    float* grads(){return head.grads();}
    const float* output() const{return scores.get();}
    sp::Model model() const {
        auto frozen=trunk.get_params(),last=prior.get_params();
        frozen.insert(frozen.end(),last.begin(),last.end());
        return {split,std::move(frozen),head.get_params()};
    }
};

#include "straight-credit.cuh"

int run_split(int argc,char** argv){
    const bool overlap=argc==11 && std::string(argv[8])=="--overlap";
    const bool persistent=overlap || (argc==11 && std::string(argv[8])=="--long-memory");
    const bool resume=persistent || (argc==10 && std::string(argv[8])=="--straight-credit");
    if(!resume && (argc!=9 || (std::string(argv[8])!="split" && std::string(argv[8])!="joint")))
        throw std::runtime_error("Expected gait motor starts session one-step new-output source-task joint|split");
    const bool split=std::string(argv[8])=="split";
    const fs::path out=argv[6];
    if(!fs::create_directory(out))throw std::runtime_error("Output already exists");
    auto source=cp::read(argv[4]);
    const auto fitted=tail::read_navigation_weights(argv[1],tail::NavigationMode::Gait);
    const auto motor=tail::steering::read_model(argv[2]);auto packed=motor.weights;
    packed.insert(packed.end(),motor.frozen_skip.begin(),motor.frozen_skip.end());
    const auto poses=depth_practice_starts(tail::read_navigation_worlds(argv[3]));
    const auto checksum=[](const char* f){return cp::checksum(cp::read(f));};
    RateIdentity id{checksum(argv[1]),checksum(argv[2]),checksum(argv[3]),motor.kind,{}};
    id.config.study=tail::steering::Study::Rate;id.config.material=motor.material;
    Stream stream;const auto s=stream.value;bind_rate_runtime(id);
    device_ptr<tail::NavigationWorld> starts(poses.size());starts.copy_from_host(poses.data(),poses.size());
    device_ptr<float> gait(fitted.size()),offset(packed.size());
    gait.copy_from_host(fitted.data(),fitted.size());offset.copy_from_host(packed.data(),packed.size());
    Rollout r;Ledger ledger;ledger.bank_curriculum=true;Batch batch;Events events;
    const int empty=INT_MAX;r.first_fault.copy_from_host(&empty,1);zero(r.fault_code.get(),r.fault_code.size_bytes(),s);
    nn::GpuMlp original(chooser::actor_spec(),worlds,seed),critic({{channels,32,1},{nn::Activation::Tanh,nn::Activation::Identity}},worlds,seed+1);
    nn::AdamConfig ac,cc;ac.lr=.0003f;cc.lr=.001f;ac.max_grad_norm=cc.max_grad_norm=1;
    nn::GpuAdam inherited(original.num_params(),ac),ca(critic.num_params(),cc);
    if(persistent){
        // The v1 step-16 world carrier counted 12 separate split updates
        // against its inert legacy optimizers. Verify the entire non-world
        // prefix against its original before restoring the two shell ages.
        const auto base=cp::read(argv[10]);
        cp::Writer header;rate_header(header,id,argv[7]);
        constexpr size_t tail_size=3*sizeof(uint64_t)+worlds*(sizeof(Lane)+sizeof(Counts)+sizeof(EpisodeInfo));
        if(source.size()!=base.size()||source.size()<tail_size+header.data.size()+3*sizeof(int))
            throw std::runtime_error("Missing parent world carrier");
        for(int i=1;i<=2;++i){
            const auto offset=header.data.size()+i*sizeof(int);
            int old_age,reported;
            std::memcpy(&old_age,base.data()+offset,sizeof(int));
            std::memcpy(&reported,source.data()+offset,sizeof(int));
            // The archived history-7 carrier already has the corrected shell ages.
            if(old_age!=10068||reported!=old_age+(overlap?0:12))throw std::runtime_error("Unexpected carrier ages");
            std::memcpy(source.data()+offset,&old_age,sizeof(int));
        }
        if(!std::equal(base.begin(),base.end()-tail_size,source.begin()))
            throw std::runtime_error("Carrier network or optimizer changed");
        const int enabled=1;
        CUDA_CHECK_THROW(cudaMemcpyToSymbol(continuous_practice,&enabled,sizeof(enabled)));
    }
    rate_restore(source,r,original,critic,inherited,ca,ledger,id,s,argv[7]);
    if(ledger.completed!=0||rate_payload(r,original,critic,inherited,ca,ledger,id,s,argv[7])!=source)
        throw std::runtime_error("World restore mismatch");
    if(resume)return straight::run(out,argv[9],argv[5],argv[7],r,original,critic,inherited,ca,
                                   ledger,id,s,starts,gait,offset,batch,events,persistent,overlap);
    restore_partial(argv[5],original,critic,inherited,ca);
    ++ledger.actor_steps;++ledger.critic_steps;
    const auto parent=original.get_params();
    Actor actor(split,parent);
    nn::GpuAdam aa(actor.num_params(),ac);
    const int critic_age=ca.steps();
    const auto save_actor=[&](int step){
        const auto m=actor.model();
        if(m.parent!=parent)throw std::runtime_error("Frozen parent changed");
        const auto file=(out/("actor-"+std::to_string(step)+".bin")).string();
        sp::save(file,m,id.motor,tail::distant_map::identity,tail::dual_forecast::identity);
        const auto check=sp::load(file,id.motor,tail::distant_map::identity,tail::dual_forecast::identity);
        if(check.independent!=split||check.parent!=parent||check.weights!=m.weights)
            throw std::runtime_error("Action checkpoint round-trip failed");
        return cp::checksum(cp::read(file));
    };
    save_actor(0);
    if(!permit_next(0))return 0;
    constexpr float inv=2.f;
    const auto start=Clock::now();
    if(!collect(r,actor,critic,starts,gait,offset,ledger,2,s,events,start,inv,false)||
       ledger.executed_decisions!=rows)throw std::runtime_error("Incomplete split collection");
    const double collection_s=elapsed(start);
    sp::CpuActor reference(actor.model());
    audit_collection(r,reference,inv,out,true);
    const auto post=rate_payload(r,original,critic,inherited,ca,ledger,id,s,argv[7]);
    cp::write_atomic((out/"post-collection.bin").string(),post);
    std::ofstream timing(out/"rollout.csv");timing.exceptions(std::ios::badbit|std::ios::failbit);
    timing<<"worlds,decisions,attempted_substeps,accepted_substeps,collection_s,physics_ms,observation_inference_ms\n"
          <<worlds<<','<<rows<<','<<ledger.executed_attempted<<','<<ledger.executed_accepted<<','
          <<collection_s<<','<<ledger.gpu_physics_ms<<','<<ledger.gpu_inference_ms<<std::endl;
    // Ask the controller to check the matched collection before any updates.
    if(!permit_next(-1))return 0;
    std::ofstream log(out/"optimizer.csv");log.exceptions(std::ios::badbit|std::ios::failbit);
    log<<"step,actor_adam_steps,critic_adam_steps,exact_kl,speed_or_joint_l2,turn_l2\n";
    const auto checkpoint=[&](int step){
        for(int first=0;first<rows;first+=batch_size){
            actor.forward(r.obs.get()+first*channels,batch_size,s);
            const auto logits=policy_logits(actor.output(),batch.temperature_logits.get(),batch_size*actions,inv,s);
            exact_kl<<<(batch_size+math_threads-1)/math_threads,math_threads,0,s>>>(
                r.logits.get()+first*actions,logits,r.kl.get()+first,batch_size);check_launch();
        }
        const float kl=finite_mean(r,r.kl.get(),rows,s);
        if(kl>max_kl||step!=aa.steps()||ca.steps()!=critic_age+step)
            throw std::runtime_error("Optimizer or KL gate failed");
        const auto actor_hash=save_actor(step);
        const auto w=actor.head.get_params();
        const int k=sp::width(split);
        double norm[2]{};
        for(int j=0;j<k;++j){
            const int group=split && j>=sp::speeds;
            for(int i=0;i<=sp::features;++i){
                const double x=w[i==sp::features?k*sp::features+j:j*sp::features+i];norm[group]+=x*x;
            }
        }
        cp::Writer ck;ck.value(sp::magic);ck.value<uint32_t>(1);ck.value(actor_hash);ck.value(step);
        ck.value(seed);ck.value(gamma);ck.value(lambda);ck.value(inv);ck.array(critic.get_params());
        aa.save(ck);ca.save(ck);ck.value(ca.fresh_steps());ck.value(ca.fresh_steps(1));
        cp::write_atomic((out/("optimizer-"+std::to_string(step)+".bin")).string(),ck.data);
        log<<std::setprecision(10)<<step<<','<<aa.steps()<<','<<ca.steps()<<','<<kl<<','
           <<std::sqrt(norm[0])<<','<<std::sqrt(norm[1])<<std::endl;
        return permit_next(step);
    };
    const float kl=optimize(r,batch,actor,critic,aa,ca,ledger,2,s,decisions,loss,checkpoint,inv,true);
    std::cout<<"CLOSED "<<ledger.executed_actor_steps<<" "<<ledger.executed_critic_steps<<" "<<kl<<std::endl;
    return 0;
}
} // namespace
int main(int argc,char** argv){
    try{return run_split(argc,argv);}
    catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}

#include "fork_motion.h"
#include <cuda_runtime.h>
template<class T> struct Device{
    T* ptr=nullptr;
    explicit Device(size_t count){auto s=cudaMalloc(&ptr,count*sizeof(T));if(s!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(s));}
    ~Device(){cudaFree(ptr);}
    Device(const Device&)=delete;
};
void cuda_check(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
template<class T> void upload(T* p,const T* v,size_t n){cuda_check(cudaMemcpy(p,v,n*sizeof(T),cudaMemcpyHostToDevice));}
__global__ void advance(World* worlds,Result* outputs,const int* owners,int count,int first,int decision,
    const float* gait,const float* motor,const float* parent,const float* candidate,Pond pond){
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=count)return;
    const int branch=(first+i)%branch_count;
    tick(worlds[i],outputs[i],branch%15,branch/15,decision,owners[i]?4:2,gait,motor,owners[i]?candidate:parent,pond);
}
int run(int argc,char** argv){
    if(argc!=7&&argc!=8)throw std::runtime_error("MANIFEST GAIT MOTOR PARENT CANDIDATE OUTPUT [WALL_SECONDS]");
    const auto start=std::chrono::steady_clock::now();
    const int cap=argc==8?std::stoi(argv[7]):300;if(cap<1||cap>1200)throw std::runtime_error("Invalid timeout");
    auto seconds=[&]{return std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();};
    const auto cases=entries(argv[1]);int pm=0,cm=0;
    const auto parent=c::read_weights(argv[4],&pm),candidate=c::read_weights(argv[5],&cm);
    if(pm!=2||cm!=4)throw std::runtime_error("Policy identities wrong");
    // Check our deterministic CUDA-compatible MLP evaluates every archived
    // source state's greedy choice before a single fork is simulated.
    for(const auto& e:cases){float obs[c::inputs];c::observe(e.world,larger_pond,obs,e.owner=="parent"?2:4);
        if(infer(obs,e.owner=="parent"?parent.data():candidate.data())!=e.chosen)throw std::runtime_error("Unknown archived decision: "+e.id);}
    const auto gait=t::read_navigation_weights(argv[2],t::NavigationMode::Gait);
    const auto model=t::steering::read_model(argv[3]);auto motor=model.weights;motor.insert(motor.end(),model.frozen_skip.begin(),model.frozen_skip.end());
    constexpr int batch=1440;
    Device<World> w(batch);Device<Result> r(batch);Device<int> owner(batch);
    Device<float> g(gait.size()),m(motor.size()),pa(parent.size()),ca(candidate.size());
    upload(g.ptr,gait.data(),gait.size());upload(m.ptr,motor.data(),motor.size());upload(pa.ptr,parent.data(),parent.size());upload(ca.ptr,candidate.data(),candidate.size());
    const fs::path output=argv[6];if(fs::exists(output))throw std::runtime_error("Output must be unused");
    std::ofstream rows(output);rows.exceptions(std::ios::badbit|std::ios::failbit);
    write_header(rows);
    std::ofstream parity(output.string()+".parity.csv");parity<<"id,action,variant,cpu_fault,gpu_fault,cpu_accept,gpu_accept,cpu_min_mm,gpu_min_mm,cpu_end_mm,gpu_end_mm,cpu_pass,gpu_pass\n";
    const int total=int(cases.size())*branch_count;int checked=0,completed=0;uint64_t steps=0,attempts=0; int parity_bad=0;
    cudaDeviceProp prop{};cuda_check(cudaGetDeviceProperties(&prop,0));
    for(int first=0;first<total;first+=batch){
        int n=std::min(batch,total-first);
        std::vector<World> bodies(n);std::vector<Result> results(n);std::vector<int> owners(n);
        for(int i=0;i<n;++i){const auto& e=cases[(first+i)/branch_count];bodies[i]=e.world;owners[i]=e.owner=="candidate";}
        upload(w.ptr,bodies.data(),n);upload(r.ptr,results.data(),n);upload(owner.ptr,owners.data(),n);
        for(int d=0;d<50;++d){
            if(seconds()>cap)throw std::runtime_error("Wall cap reached");
            advance<<<(n+7)/8,8>>>(w.ptr,r.ptr,owner.ptr,n,first,d,g.ptr,m.ptr,pa.ptr,ca.ptr,larger_pond);
            cuda_check(cudaGetLastError());if(d%5==4)cuda_check(cudaDeviceSynchronize());
        }
        cuda_check(cudaMemcpy(results.data(),r.ptr,n*sizeof(Result),cudaMemcpyDeviceToHost));
        for(int i=0;i<n;++i){const int k=first+i, index=k/branch_count,b=k%branch_count,variant=b/15,a=b%15;
            const auto& e=cases[index];const auto& z=results[i];
            if(z.fault!=0&&z.fault!=2)throw std::runtime_error("Unexpected native/numeric fault at "+e.id);
            if(!std::isfinite(z.min_gap)||z.steps<=0||(!z.fault&&z.steps!=(variant?32000:19200)))throw std::runtime_error("Invalid horizon/work");
            write_row(rows,e,z,variant,a);
            steps+=z.steps;attempts+=z.attempted;++completed;
            // Audit one chosen-action continuation for every distinct sequence
            // plus frozen controls across sampled fixed/held-out geometries.
            if((index%9==0 && a==e.chosen && (variant==0||variant==1)) ||
               (index==int(cases.size())-1&&a==2&&variant==3)){
                auto body=e.world;Result ref;
                for(int d=0;d<50;++d)tick(body,ref,a,variant,d,e.owner=="parent"?2:4,gait.data(),motor.data(),e.owner=="parent"?parent.data():candidate.data(),larger_pond);
                parity<<e.id<<','<<a<<','<<variant<<','<<ref.fault<<','<<z.fault<<','<<ref.steps<<','<<z.steps<<','<<1000*ref.min_gap<<','<<1000*z.min_gap<<','<<1000*ref.end_gap<<','<<1000*z.end_gap<<','<<pass(ref,variant)<<','<<pass(z,variant)<<'\n';
                ++checked;
                if(pass(ref,variant)!=pass(z,variant)||ref.fault!=z.fault||std::abs(ref.steps-z.steps)>1||std::abs(ref.min_gap-z.min_gap)>.00025||std::abs(ref.end_gap-z.end_gap)>.00025)++parity_bad;
            }
        }
        rows.flush();parity.flush();
    }
    std::ofstream summary(output.string()+".json");
    summary<<"{\"device\":\""<<prop.name<<"\",\"states\":"<<cases.size()<<",\"branches\":"<<completed<<",\"attempted_substeps\":"<<attempts<<",\"accepted_substeps\":"<<steps<<",\"parity_branches\":"<<checked<<",\"parity_misses\":"<<parity_bad<<",\"elapsed_s\":"<<seconds()<<",\"optimizer_updates\":0}\n";
    std::cout<<completed<<" branches, "<<checked<<" sampled CPU references, "<<parity_bad<<" parity misses, "<<seconds()<<" s\n";
    return parity_bad?2:0;
}
int main(int argc,char** argv){try{return run(argc,argv);}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}

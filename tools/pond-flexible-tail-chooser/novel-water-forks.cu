#include "novel-water-forks.h"
#include "cuda/cuda_memory.h"
using Pond=cudarl::pond_geometry_v1::Parameters;
__global__ void sense(World* states,Observation* obs,int n,Pond larger_pond) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    auto& w=states[i];auto& o=obs[i];
    if(w.fault){for(auto& x:o.x)x=0;return;}
    rc::observe<false>(w,larger_pond,o.x,6);
    auto v=ft::fast::feedback_sample(w.motor);
    auto d=v.reliable?v.velocity_m_s:w.motor.navigation.motion.body.orientation.rotate({1,0,0});
    d.y=0;float len=ph::norm(d);if(len>.0001f)d=d/len;
    o.cell80=ft::chooser::cell_index(w.pose.com_m+d*.08f);
    o.cell240=ft::chooser::cell_index(w.pose.com_m+d*.24f);
}
__global__ void projections(const World* states,Observation* obs,Pond larger_pond) {
    const int i=blockIdx.x,j=threadIdx.x,a=j%M;
    if(j>=30||(j>=15&&a%5==2)||states[i].fault)return;
    const auto p=ft::dual_forecast::forecast<true>(states[i].motor,larger_pond,true,j);
    float v=ph::clamp((j>=15?p.pulse[a]:p.held[a])/.08f,-1.f,1.f);
    obs[i].x[35+j]=v;
    if(a%5==2)obs[i].x[50+a]=v;
}
__global__ void swim(World* worlds,const Request* commands,Result* results,int n,const float* gait,const float* motor,Pond larger_pond){
    const int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
    World& w=worlds[i];Result r{};
    if(w.fault){r.fault=w.fault;results[i]=r;return;}
    const auto start=w.pose.com_m;
    const auto course=ft::fast::feedback_sample(w.motor).velocity_m_s;
    const int visits=w.visits;
    const int group=(commands[i].lane/2)%8;
    const double gap=ft::shoreline_clearance_m(larger_pond,w.motor.navigation.motion.body,w.pose);
    const bool tangent=group>=2&&group<4&&gap>0&&gap<=ft::near_shore_m;
    if(!rc::accept(w,commands[i].action)){r.fault=-1;results[i]=r;return;}
    bool stayed=true;
    for(int k=0;k<10&&!w.fault;++k){
        const auto before=w.pose.com_m;
        // Only the cell already occupied at entry can qualify for credit
        // in the next 80 ms. Preserve its pre-credit score across the call.
        const int cell=w.entry_cell;
        float entry_value=1.f;
        if(cell>=0&&ft::chooser::seen(w,cell))entry_value=.25f*ft::chooser::revisit_fraction(w,cell,w.motor.navigation.motion.controls+4);
        const auto chunk=rc::advance(w,gait,motor,larger_pond,4,tangent);
        r.reward+=chunk.reward;r.ticks+=chunk.controls;stayed&=chunk.stayed_near;
        r.travel+=ph::norm(ft::chooser::horizontal(w.pose.com_m-before))*1000.f;
        if(w.fault){r.stop=-5.f;break;}
        const auto feedback=ft::fast::feedback_sample(w.motor);
        const float speed=ph::norm(feedback.velocity_m_s);
        const float dt=chunk.controls*ft::motor_control_s;
        if(speed>=.006f){
            const int now=w.motor.navigation.motion.controls;
            float novelty=ft::chooser::novelty_at(w,w.pose.com_m,now);
            if(w.entry_credited&&w.recent[(w.recent_index+ft::chooser::recent_cells-1)%ft::chooser::recent_cells].control==now){
                novelty=entry_value;
                r.visit+=novelty*.6f;
            }
            r.transport+=dt*.04f*(.05f+.95f*novelty);
        }else {r.slow+=chunk.controls;r.stall-=.10f*dt;}
    }
    r.cells=w.visits-visits;r.fault=w.fault;
    if(!w.fault){
        r.hits=ft::regional::new_regions(w,visits);
        r.regional=ft::regional::reward_per_region*r.hits;
        if(tangent&&stayed){
            const auto end=w.pose.com_m;
            const auto bed=cudarl::pond_geometry_v1::sample(larger_pond,.5*(start.x+end.x),.5*(start.z+end.z));
            float slope=hypotf(float(bed.normal.x),float(bed.normal.z)),dt=r.ticks*ft::motor_control_s;
            auto d=end-start;float dist=hypotf(d.x,d.z);
            if(bed.valid&&slope>1.e-4f&&dist>=.006f*dt){
                float along=fabsf((d.x*float(bed.normal.z)-d.z*float(bed.normal.x))/slope);
                r.tangent=.16f*dt*ph::clamp((along/dist-.85f)/.15f,0.f,1.f)*fminf(1.f,along/(.008f*dt));
            }
        }
    }
    r.reward+=r.tangent;r.reward+=r.regional;
    auto final_v=ft::fast::feedback_sample(w.motor).velocity_m_s;
    r.turn=ft::yaw_offset_error(course,final_v)*180.f/ft::pi;
    results[i]=r;
}

namespace {
device_ptr<World> pool;
device_ptr<float> frozen_gait,packed_motor;
device_ptr<Observation> features;
device_ptr<Result> scores;
device_ptr<Request> requests;
int size=0;
}
void init(const std::vector<float>& gait,const std::vector<float>& motor,int capacity){
    const auto& surface=ft::dual_forecast::host_map(larger_pond);
    CUDA_CHECK_THROW(cudaMemcpyToSymbol(ft::dual_forecast::device_map,surface.data(),sizeof(surface)));
    pool.allocate(capacity);features.allocate(capacity);scores.allocate(capacity);requests.allocate(capacity);
    frozen_gait.allocate(gait.size());frozen_gait.copy_from_host(gait.data(),gait.size());
    packed_motor.allocate(motor.size());packed_motor.copy_from_host(motor.data(),motor.size());
}
void reset_states(const std::vector<World>& w){size=int(w.size());pool.copy_from_host(w.data(),size);}
void read_states(std::vector<World>& w){w.resize(size);pool.copy_to_host(w.data(),size);}
void observe(std::vector<Observation>& obs){
    sense<<<(size+7)/8,8>>>(pool.get(),features.get(),size,larger_pond);
    CUDA_CHECK_THROW(cudaGetLastError());
    projections<<<size,32>>>(pool.get(),features.get(),larger_pond);
    CUDA_CHECK_THROW(cudaGetLastError());
    obs.resize(size);features.copy_to_host(obs.data(),size);
}
void advance(const std::vector<Request>& commands,std::vector<Result>& outcomes){
    if(int(commands.size())!=size)throw std::runtime_error("Request count mismatch");
    requests.copy_from_host(commands.data(),size);
    swim<<<(size+7)/8,8>>>(pool.get(),requests.get(),scores.get(),size,frozen_gait.get(),packed_motor.get(),larger_pond);
    CUDA_CHECK_THROW(cudaGetLastError());
    outcomes.resize(size);scores.copy_to_host(outcomes.data(),size);
}

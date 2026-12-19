#include "habitat_config.h"
#include "rl/flexible_tail_rate_chooser.h"
#include <cuda_runtime.h>
#include <fstream>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <vector>
namespace t=cudarl::flexible_tail;
namespace p=cudarl::physics;
namespace geo=cudarl::pond_geometry_v1;
namespace ck=cudarl::checkpoint;
struct Input { p::BodyState body; float targets[2]; int steps; float dt; };
struct Output { double old_gap,gap,minimum; p::V com,velocity; int accepted; bool valid; };
CUDARL_HD Output test(Input in,geo::Parameters pond) {
    auto pose=t::snapshot(in.body);
    Output r{t::submerged_gap_m(pond,in.body,pose),t::motion_wet_gap_m(pond,in.body,pose)};
    r.minimum=r.gap;r.valid=true;
    for(int i=0;i<in.steps;++i){
        t::StepInfo info{};
        if(!t::step(in.body,in.targets,in.dt,info)){r.valid=false;break;}
        pose=t::snapshot(in.body);
        const double gap=t::motion_wet_gap_m(pond,in.body,pose);
        r.minimum=fmin(r.minimum,gap);
        if(!(gap>0))break;
        ++r.accepted;
    }
    r.com=pose.com_m;r.velocity=pose.com_velocity_m_s;return r;
}
__global__ void measure(const Input* in,Output* out,int count,geo::Parameters pond){
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<count)out[i]=test(in[i],pond);
}
void check(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
struct Fixture {std::string name;int expected;double witness;int ref;};
p::V witness(const p::BodyState& body,bool tip,bool surface) {
    if(tip)return t::snapshot(body).spine_m[t::stations];
    return body.position*p::scale+body.orientation.rotate({0,(surface?1.f:-1.f)*p::body_geometry(0).half_height,0});
}
int main(int argc,char** argv){try{
    if(argc<3 || std::filesystem::exists(argv[1]))
        throw std::runtime_error("Require a fresh CSV and rejected worlds");
    std::vector<Input> inputs;std::vector<Fixture> cases;
    auto add=[&](Input in,std::string name,int expected,double level=0.,int ref=-1){
        inputs.push_back(in);cases.push_back({name,expected,level,ref});
    };
    for(int a=2;a<argc;++a){
        const auto data=ck::read(argv[a]);ck::Reader reader{data};
        if(reader.value<uint32_t>()!=1) throw std::runtime_error("Unexpected snapshot schema");
        const auto w=reader.value<t::rate_chooser::World>();reader.finish();
        if(w.fault!=t::rate_chooser::Clearance)throw std::runtime_error("Invalid stop");
        Input original{w.motor.navigation.motion.body,{w.motor.targets[0],w.motor.targets[1]},16,t::motor_substep_s};
        const int baseline=int(inputs.size());
        add(original,"rejected_20ms",1);
        auto half=original;half.dt*=.5f;half.steps*=2;add(half,"half_timestep",1,0,baseline);
        for(bool surface:{false,true})for(bool tip:{false,true})for(double overlap:{.001,.0000005}){
            auto f=original;f.steps=0;
            f.body.orientation=p::axis_rotation({0,0,1},(tip!=surface?.65f:-.65f));
            const auto q=witness(f.body,tip,surface);
            const auto bed=geo::sample(larger_pond,q.x,q.z);
            if(!bed.valid||bed.region!=geo::SubmergedSlope)throw std::runtime_error("Expected curved bed");
            const double boundary=surface?0.:bed.height_m;
            f.body.position.y+=float((boundary+(surface?overlap:-overlap)-q.y)/p::scale);
            const double y=witness(f.body,tip,surface).y;
            const double gap=surface?-y:y-boundary;
            if(gap>=0 || fabs(gap+overlap)>1e-7)throw std::runtime_error("Geometric witness missed its placement");
            add(f,std::string(surface?"surface_":"bed_")+(tip?"tail_":"head_")+(overlap>.0001?"1mm":"0.5um"),-1,gap);
        }
        auto flat=original;flat.steps=0;flat.body.position.x=0;flat.body.position.z=0;
        add(flat,"clear_flat_bit_exact",1);
#ifdef CUDARL_CERTIFY_CAPSULE
        // Exact top of the original enclosing capsules over the flat bed.
        for(double clearance:{.0000005,.000002}){
            auto f=flat;
            const auto highest=[&](){
                double top=double((f.body.position*p::scale).y)+.011;
                const auto pose=t::snapshot(f.body);
                for(const auto& s:pose.spine_m)top=fmax(top,double(s.y)+.012);
                return top;
            };
            f.body.position.y+=float((-clearance-highest())/p::scale);
            const double measured=-highest();
            if(fabs(measured-clearance)>1e-7)throw std::runtime_error("surface pad fixture placement");
            add(f,clearance>1e-6?"surface_pad_clear":"surface_pad_inside",clearance>1e-6?1:-1,measured);
        }
#endif
    }
    Input* device_in=nullptr;Output* device_out=nullptr;const int n=int(inputs.size());
    check(cudaMalloc(&device_in,n*sizeof(Input)));check(cudaMalloc(&device_out,n*sizeof(Output)));
    check(cudaMemcpy(device_in,inputs.data(),n*sizeof(Input),cudaMemcpyHostToDevice));
    measure<<<(n+31)/32,32>>>(device_in,device_out,n,larger_pond);check(cudaGetLastError());
    std::vector<Output> gpu(n),cpu;check(cudaMemcpy(gpu.data(),device_out,n*sizeof(Output),cudaMemcpyDeviceToHost));
    check(cudaFree(device_in));check(cudaFree(device_out));
    std::ofstream file(argv[1]);file.exceptions(std::ios::badbit|std::ios::failbit);
    file<<"world,fixture,known_witness_mm,old_gap_mm,new_gap_mm,cuda_gap_mm,min_cpu_mm,min_gpu_mm,accepted,COM_parity_mm,velocity_parity_mm_s,half_step_COM_mm,pass\n"<<std::setprecision(12);
    int misses=0,world_index=-1;
    for(int i=0;i<n;++i){
        cpu.push_back(test(inputs[i],larger_pond));const auto& c=cpu.back();const auto& g=gpu[i];const auto& f=cases[i];
        const auto pos=p::norm(c.com-g.com),vel=p::norm(c.velocity-g.velocity);
        const double half=f.ref>=0?p::norm(c.com-cpu[f.ref].com):0.;
        bool pass=c.valid&&g.valid&&c.accepted==inputs[i].steps&&g.accepted==c.accepted&&
            ((c.gap>0)==(f.expected>0))&&((g.gap>0)==(f.expected>0))&&
            fabs(c.gap-g.gap)<=1e-6&&fabs(c.minimum-g.minimum)<=1e-6&&pos<=1e-6&&vel<=1e-5&&half<=.00025;
        if(f.name=="rejected_20ms")pass=pass&&c.old_gap<=0&&c.minimum>0;
        if(f.name=="clear_flat_bit_exact")pass=pass&&c.old_gap==c.gap&&g.old_gap==g.gap;
        if(f.expected<0)pass=pass&&c.gap<=f.witness+1e-7;
        if(f.name=="rejected_20ms")++world_index;
        file<<world_index<<','<<f.name<<','<<1000*f.witness<<','<<1000*c.old_gap<<','<<1000*c.gap<<','<<1000*g.gap<<','
            <<1000*c.minimum<<','<<1000*g.minimum<<','<<c.accepted<<','<<1000*pos<<','<<1000*vel<<','<<1000*half<<','<<pass<<'\n';
        misses+=!pass;
    }
    std::cout<<n-misses<<"/"<<n<<" clearance and timestep cases passed on CPU and CUDA\n";return misses?1:0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 2;}}

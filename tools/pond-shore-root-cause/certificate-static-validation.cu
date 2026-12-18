#include "habitat_config.h"
#include "rl/flexible_tail_rate_chooser.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
namespace t=cudarl::flexible_tail; namespace p=cudarl::physics; namespace geo=cudarl::pond_geometry_v1; namespace ck=cudarl::checkpoint;
struct Case {p::BodyState body; bool proof;};
struct Result {double broad,local,zero[7];int reason[7];};
CUDARL_HD Result evaluate(Case c,geo::Parameters pond){
    Result r{};const auto pose=t::snapshot(c.body);r.broad=t::submerged_gap_m(pond,c.body,pose);
    r.local=t::motion_wet_gap_m(pond,c.body,pose);
    if(c.proof)for(int j=0;j<7;++j){const auto a=j?pose.spine_m[j-1]:c.body.position*p::scale;
        const auto b=j?pose.spine_m[j]:a;t::ProofTrace tr{};
        r.zero[j]=t::certify_capsule<0>(pond,a,b,j?.012:.011,-.123456789,&tr);r.reason[j]=int(tr.reason);}
    return r;
}
__global__ void kernel(const Case* cases,Result* results,int count,geo::Parameters pond){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<count)results[i]=evaluate(cases[i],pond);}
void ckerr(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
struct Metadata{std::string fixture;int world;double witness;};
double point_gap(p::V q){const auto terrain=geo::sample(larger_pond,q.x,q.z);if(!terrain.valid)return -1.;return std::min(double(q.y)-terrain.height_m,-double(q.y));}
double sampled_body_gap(const p::BodyState& body){
    t::Geometry geom{};t::shape(body,geom);const auto& head=geom.body[0];const auto g=p::body_geometry(0);double best=1.;
    for(int i=0;i<=16;++i){double lat=-geo::pi/2+geo::pi*i/16;for(int j=0;j<48;++j){double a=2*geo::pi*j/48;
        p::V local{float(.5*g.length*std::cos(lat)*std::cos(a)),float(g.half_height*std::sin(lat)),float(g.half_width*std::cos(lat)*std::sin(a))};
        best=std::min(best,point_gap(head.center+head.q.rotate(local)));}}
    for(int i=0;i<t::stations;++i){const auto& link=geom.body[i+1];const float rad=t::rib_radius((i+.5f)/t::stations);
        for(int k=0;k<=4;++k){const auto center=geom.spine[i]+(geom.spine[i+1]-geom.spine[i])*(float(k)/4.f);best=std::min(best,point_gap(center));
            for(int j=0;j<32;++j){float a=float(2*geo::pi*j/32);best=std::min(best,point_gap(center+link.q.rotate({0,rad*cosf(a),rad*sinf(a)})));}}}
    return best;
}
int main(int argc,char** argv){try{
    if(argc!=14||std::filesystem::exists(argv[1]))throw std::runtime_error("Expected fresh output CSV and 12 stop states");
    std::vector<Case> cases;std::vector<Metadata> meta;
    const double shifts[]={-.020,-.005,-.001,-.0001,0,.0001,.001,.005};const double gaps[]={-.001,-.0000005,.0000005,.000002};
    for(int w=0;w<12;++w){auto data=ck::read(argv[w+2]);ck::Reader rd{data};if(rd.value<uint32_t>()!=1)throw std::runtime_error("bad snapshot");
        auto state=rd.value<t::rate_chooser::World>();rd.finish();if(state.fault!=t::rate_chooser::Clearance)throw std::runtime_error("expected guard stop");
        auto add=[&](p::BodyState b,std::string name,double witness,bool proof=false){cases.push_back({b,proof});meta.push_back({name,w,witness});};
        for(double shift:shifts){auto b=state.motor.navigation.motion.body;b.position.y+=float(shift/p::scale);add(b,"vertical_"+std::to_string(shift),0.,shift==0.);}
        for(bool surface:{false,true})for(bool tail:{false,true})for(double desired:gaps){
            auto b=state.motor.navigation.motion.body;b.orientation=p::axis_rotation({0,0,1},(tail!=surface?.65f:-.65f));
            auto witness=[&](){return tail?t::snapshot(b).spine_m[t::stations]:b.position*p::scale+b.orientation.rotate({0,(surface?1.f:-1.f)*p::body_geometry(0).half_height,0});};
            auto q=witness();auto bed=geo::sample(larger_pond,q.x,q.z);if(!bed.valid)throw std::runtime_error("invalid fixture terrain");
            b.position.y+=float(((surface?-desired:bed.height_m+desired)-q.y)/p::scale);q=witness();
            double actual=surface?-double(q.y):double(q.y)-bed.height_m;if(std::abs(actual-desired)>1e-7)throw std::runtime_error("fixture placement mismatch");
            add(b,std::string(surface?"surface_":"bed_")+(tail?"tail_":"head_")+std::to_string(desired),actual);
        }
    }
    if(cases.size()!=288)throw std::runtime_error("wrong static case count");
    Case* dc=nullptr;Result* dr=nullptr;ckerr(cudaMalloc(&dc,cases.size()*sizeof(Case)));ckerr(cudaMalloc(&dr,cases.size()*sizeof(Result)));
    ckerr(cudaMemcpy(dc,cases.data(),cases.size()*sizeof(Case),cudaMemcpyHostToDevice));kernel<<<(int(cases.size())+31)/32,32>>>(dc,dr,int(cases.size()),larger_pond);ckerr(cudaGetLastError());
    std::vector<Result> gpu(cases.size());ckerr(cudaMemcpy(gpu.data(),dr,cases.size()*sizeof(Result),cudaMemcpyDeviceToHost));ckerr(cudaFree(dc));ckerr(cudaFree(dr));
    std::ofstream out(argv[1]);out.exceptions(std::ios::failbit|std::ios::badbit);out<<std::setprecision(12);
    out<<"world,fixture,witness_m,sampled_body_min_m,broad_m,cpu_m,gpu_m,unsafe_positive,sign_mismatch,abs_diff_m,zero_work_pass,pass\n";
    int fail=0;for(size_t i=0;i<cases.size();++i){auto cpu=evaluate(cases[i],larger_pond);const auto g=gpu[i];const double sampled=sampled_body_gap(cases[i].body);
        bool unsafe=(sampled<=1e-6)&&(cpu.local>0||g.local>0);bool mismatch=(cpu.local>0)!=(g.local>0);bool proof=true;
        if(cases[i].proof)for(int j=0;j<7;++j)proof=proof&&cpu.zero[j]==-.123456789&&g.zero[j]==-.123456789&&
            cpu.reason[j]==int(t::ProofExit::WorkLimit)&&g.reason[j]==int(t::ProofExit::WorkLimit);
        const bool ok=std::isfinite(cpu.local)&&std::isfinite(g.local)&&!unsafe&&!mismatch&&std::abs(cpu.local-g.local)<=1e-6&&proof;
        out<<meta[i].world<<','<<meta[i].fixture<<','<<meta[i].witness<<','<<sampled<<','<<cpu.broad<<','<<cpu.local<<','<<g.local<<','<<unsafe<<','<<mismatch<<','<<std::abs(cpu.local-g.local)<<','<<proof<<','<<ok<<'\n';fail+=!ok;}
    std::cout<<cases.size()-fail<<'/'<<cases.size()<<" static cases passed; zero optimizer updates; zero physical steps\n";return fail?1:0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 2;}}

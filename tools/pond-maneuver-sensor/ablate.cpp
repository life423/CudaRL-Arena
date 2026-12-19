#include "rl/flexible_tail_rate_chooser.h"
#include "habitat_config.h"
#include "nn/mlp_cpu.h"
#include <algorithm>
#include <array>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <set>

namespace cho=cudarl::flexible_tail::rate_chooser;
namespace room=cudarl::flexible_tail::maneuver_room;
namespace ck=cudarl::checkpoint;
namespace fs=std::filesystem;
using Network=cudarl::nn::CpuMlp<float>;
using Vec=std::array<float,cho::actions>;

void require(bool x, const char* msg){if(!x)throw std::runtime_error(msg);}
struct Output{Vec logits,prob;int action;};
Output infer(Network& policy,const float* inputs){
    policy.forward(inputs,1);Output out{};
    std::copy_n(policy.output(),cho::actions,out.logits.begin());
    out.action=int(std::max_element(out.logits.begin(),out.logits.end())-out.logits.begin());
    float sum=0;for(int i=0;i<cho::actions;++i){
        require(std::isfinite(out.logits[i]),"Nonfinite logit");
        out.prob[i]=std::exp(out.logits[i]-out.logits[out.action]);sum+=out.prob[i];
    }
    for(auto& v:out.prob)v/=sum;
    return out;
}
struct Totals{
    unsigned n=0,flips=0,parent_flips=0,valid=0;
    double top_probability=0,chosen_probability=0,logit=0,peak_logit=0,tv=0,max_abs_probability=0;
    void add(const Output& full,const Output& off,const Output& parent,bool present){
        ++n;valid+=present;
        flips+=full.action!=off.action;parent_flips+=full.action!=parent.action;
        top_probability+=std::abs(full.prob[full.action]-off.prob[off.action]);
        chosen_probability+=full.prob[full.action]-off.prob[full.action];
        double delta=0,worst=0,mass=0;
        for(int i=0;i<cho::actions;++i){
            const double pd=std::abs(double(full.prob[i])-off.prob[i]);
            const double ld=std::abs(double(full.logits[i])-off.logits[i]);
            delta+=ld;worst=std::max(ld,worst);mass+=pd;
            max_abs_probability=std::max(max_abs_probability,pd);
        }
        logit+=delta/cho::actions;peak_logit=std::max(peak_logit,worst);tv+=.5*mass;
    }
};
int run(int argc,char**argv){
    require(argc==5,"Usage: maneuver_ablate FROZEN_SELECTED_ACTOR PARENT_ACTOR SESSION8 NEW_OUTPUT");
    const fs::path dest=argv[4];
    require(fs::create_directories(dest),"Fresh diagnostic output required");
    Network candidate(cho::actor_spec()),parent(cho::actor_spec());
    int cand_mode=-1,parent_mode=-1;
    candidate.params()=cho::read_weights(argv[1],&cand_mode);
    parent.params()=cho::read_weights(argv[2],&parent_mode);
    require(cand_mode==4&&(parent_mode==2||parent_mode==4),"Unexpected actor schema");
    const auto bytes=ck::read(argv[3]);ck::Reader r{bytes};
    require(r.value<uint32_t>()==0x52435446&&r.value<uint32_t>()==4,"Wrong session schema");
    require(r.array<char>(64).size()==64,"Wrong task identity");
    for(int v:{1024,8,50,15,1024,4,40,128})require(r.value<int>()==v,"Wrong training configuration");
    const auto lane_bytes=r.value<unsigned>(),counts=r.value<unsigned>();
    require(lane_bytes>=sizeof(cho::World)+8&&counts==136,"Wrong lane layout");
    for(int i=0;i<3;++i)r.value<uint64_t>();
    r.value<cudarl::flexible_tail::steering::Kind>();r.value<cudarl::flexible_tail::steering::Config>();
    for(int i=0;i<8;++i)r.value<float>();r.value<cudarl::pond_geometry_v1::Parameters>();
    require(r.value<int>()==1200&&r.value<unsigned>()==32&&r.value<int>()==8,"Wrong fixed audit checkpoint");
    const size_t count_tag=bytes.size()-8-1024*32-1024*counts-8;
    const size_t lane_tag=count_tag-1024*lane_bytes-8;
    r.position=lane_tag;require(r.value<uint64_t>()==1024,"Missing lanes");
    r.position=count_tag;require(r.value<uint64_t>()==1024,"Missing input counts");
    std::set<std::vector<uint8_t>> poses;std::map<std::string,Totals> totals;
    unsigned stale=0,duplicates=0;
    for(int i=0;i<1024;++i){
        r.position=lane_tag+8+i*lane_bytes;
        const auto w=r.value<cho::World>();r.value<uint32_t>();const auto pending=r.value<bool>();
        if(pending||!cho::ready(w)){++stale;continue;}
        const auto& b=w.motor.navigation.motion.body;
        ck::Writer p;p.value(b.position);p.value(b.orientation);p.value(b.angle);p.value(b.velocity);
        if(!poses.insert(std::move(p.data)).second){++duplicates;continue;}
        const int depth=int(std::lround(-1000*w.motor.navigation.motion.request.origin_m.y));
        require(depth==72||depth==75||depth==80,"Unexpected depth");
        float input[cho::inputs];room::Forecast forecast;
        cho::observe(w,larger_pond,input,4,&forecast);
        const auto on=infer(candidate,input);
        std::fill(input+35,input+cho::inputs,0.f);
        const auto off=infer(candidate,input),orig=infer(parent,input);
        for(const auto& group:{std::string("all"),std::to_string(depth),std::string(w.gap_m<=.020?"gap_le20mm":"gap_gt20mm")})
            totals[group].add(on,off,orig,forecast.valid);
    }
    std::ofstream out(dest/"by-group.csv");out<<std::setprecision(10);
    out<<"group,unique_states,reliable_forecasts,greedy_flips_vs_masked,greedy_flips_vs_parent,mean_abs_top_confidence_delta,mean_signed_full_choice_probability_delta,mean_abs_action_logit_delta,max_abs_action_logit_delta,mean_total_variation,max_abs_action_probability_delta\n";
    for(const auto& [group,t]:totals)out<<group<<','<<t.n<<','<<t.valid<<','<<t.flips<<','<<t.parent_flips<<','<<t.top_probability/t.n<<','<<t.chosen_probability/t.n<<','<<t.logit/t.n<<','<<t.peak_logit<<','<<t.tv/t.n<<','<<t.max_abs_probability<<'\n';
    require(totals.count("72")&&totals.count("75")&&totals.count("80")&&poses.size()+stale+duplicates==1024,"Incomplete sample accounting");
    std::ofstream s(dest/"accounting.json");s<<"{\"source_lanes\":1024,\"unique_physical_decisions\":"<<poses.size()<<",\"pending_reset_or_not_ready\":"<<stale<<",\"duplicate_poses\":"<<duplicates<<",\"source_update\":8,\"physics_substeps\":0,\"optimizer_updates\":0}\n";
    return 0;
}
int main(int argc,char**argv){try{return run(argc,argv);}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}


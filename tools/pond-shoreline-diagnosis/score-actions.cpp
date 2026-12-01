#include "habitat_config.h"
#include "rl/flexible_tail_rate_chooser.h"
#include "nn/mlp_cpu.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>

namespace chooser=cudarl::flexible_tail::rate_chooser;
namespace room=cudarl::flexible_tail::maneuver_room;
using Actor=cudarl::nn::CpuMlp<float>;
using Scores=std::array<float,chooser::actions>;
Scores scores(Actor& actor,const float* input){
    actor.forward(input,1);
    Scores result;
    std::copy_n(actor.output(),result.size(),result.begin());
    for(auto v:result) if(!std::isfinite(v)) throw std::runtime_error("Invalid score");
    return result;
}
int greedy(const Scores& v){return int(std::max_element(v.begin(),v.end())-v.begin());}
Scores probabilities(const Scores& v){
    const auto best=v[greedy(v)];
    Scores p;double total=0;
    for(size_t a=0;a<p.size();++a){p[a]=std::exp(v[a]-best);total+=p[a];}
    for(auto& a:p) a=float(a/total);
    return p;
}
int main(int argc,char** argv){
    try{
        if(argc!=5) throw std::runtime_error("Usage: score_actions states.tsv parent.bin candidate.bin new.csv");
        Actor parent(chooser::actor_spec()),candidate(chooser::actor_spec());
        int pm=-1,cm=-1;
        parent.params()=chooser::read_weights(argv[2],&pm);
        candidate.params()=chooser::read_weights(argv[3],&cm);
        if(pm!=2||cm!=4) throw std::runtime_error("Unexpected observer");
        std::ifstream input(argv[1]);std::ofstream output;
        if(!input||std::filesystem::exists(argv[4])) throw std::runtime_error("Require manifest and fresh output");
        output.exceptions(std::ios::badbit|std::ios::failbit);output.open(argv[4]);
        std::string line;std::getline(input,line);
        output<<"id,owner,depth_mm,phase,control,source_choice,action,prediction_valid,pred_min_gap_mm,optimistic_gap_mm,parent_logit,parent_probability,candidate_logit,candidate_probability,masked_logit,masked_probability,parent_choice,candidate_choice,masked_choice\n"<<std::setprecision(10);
        int n=0;
        while(std::getline(input,line)){
            if(line.empty())continue;
            if(line.back()=='\r')line.pop_back();
            std::istringstream row(line);std::array<std::string,7> f;
            for(auto& field:f) if(!std::getline(row,field,'\t'))throw std::runtime_error("Missing snapshot field");
            auto bytes=cudarl::checkpoint::read(f[6]);
            cudarl::checkpoint::Reader reader{bytes};
            if(reader.value<uint32_t>()!=1)throw std::runtime_error("Snapshot version");
            const auto world=reader.value<chooser::World>();reader.finish();
            if(!chooser::ready(world))throw std::runtime_error("State is not a chooser decision");
            float inputs[chooser::inputs];
            room::Forecast forecast;
            chooser::observe(world,larger_pond,inputs,cm,&forecast);
            const auto full=scores(candidate,inputs);
            std::fill(inputs+35,inputs+chooser::inputs,0.f);
            const auto masked=scores(candidate,inputs);
            chooser::observe(world,larger_pond,inputs,pm);
            const auto old=scores(parent,inputs);
            const auto fp=probabilities(full),mp=probabilities(masked),op=probabilities(old);
            if(greedy(f[1]=="parent"?old:full)!=std::stoi(f[5])) throw std::runtime_error("Recorded decision mismatch "+f[0]);
            for(int a=0;a<chooser::actions;++a){
                output<<f[0]<<','<<f[1]<<','<<f[2]<<','<<f[3]<<','<<f[4]<<','<<f[5]<<','<<a<<','<<forecast.valid<<','
                      <<forecast.minimum_gap_m[a]*1000.<<','<<forecast.optimistic_gap_m[a]*1000.<<','
                      <<old[a]<<','<<op[a]<<','<<full[a]<<','<<fp[a]<<','<<masked[a]<<','<<mp[a]<<','
                      <<greedy(old)<<','<<greedy(full)<<','<<greedy(masked)<<'\n';
            }
            ++n;
        }
        std::cout<<n<<" identical state comparisons\n";return 0;
    }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}

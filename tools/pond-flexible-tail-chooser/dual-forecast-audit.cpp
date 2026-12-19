#include "habitat_config.h"
#include "nn/mlp_cpu.h"
#include "rl/flexible_tail_rate_chooser.h"
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
namespace t=cudarl::flexible_tail;
namespace ph=cudarl::physics;
namespace fs=std::filesystem;
namespace rc=t::rate_chooser;
using Actor=cudarl::nn::CpuMlp<float>;

int decision(Actor& actor,const float* observations){
    actor.forward(observations,1);
    const auto logits=actor.output();
    if(!std::all_of(logits,logits+rc::actions,ph::finite_number))
        throw std::runtime_error("invalid chooser logits");
    return int(std::max_element(logits,logits+rc::actions)-logits);
}

int main(int argc,char**argv){try{
    if(argc<4 || fs::exists(argv[2]))throw std::runtime_error("mode, fresh output, archived worlds required");
    std::ofstream out;out.exceptions(std::ios::badbit|std::ios::failbit);out.open(argv[2]);out<<std::setprecision(10);
    const bool stops=std::string(argv[1])=="proof";
    const bool influence=std::string(argv[1])=="influence";
    const bool policy=influence || std::string(argv[1])=="policy";
    const bool qualified=std::string(argv[1])=="qualified-forecast";
    if(!stops && !policy && !qualified && std::string(argv[1])!="forecast")throw std::runtime_error("unknown audit");
    Actor actor(rc::actor_spec());int mode=0;
    if(policy){
        if(argc<5)throw std::runtime_error("policy audit needs actor and states");
        actor.params()=rc::read_weights(argv[3],&mode);
        if(influence)out<<"state,probe,decision,perturbed,margin_logit,tv,p_straight,p_straight_perturbed,feature_span\n";
        else out<<"state,previous,decision,without_forecasts\n";
    }else if(stops)out<<"state,link,reason,visits,extended_reason,extended_visits,extended_lower_mm\n";
    else out<<"state,action,held_mm,pulse_mm\n";
    for(int i=policy?4:3;i<argc;++i){
        auto bytes=cudarl::checkpoint::read(argv[i]);cudarl::checkpoint::Reader in{bytes};
        if(in.value<uint32_t>()!=1)throw std::runtime_error("world snapshot schema");
        const auto w=in.value<t::rate_chooser::World>();in.finish();
        if(policy){
            float obs[rc::inputs];rc::observe(w,larger_pond,obs,mode);
            const int selected=decision(actor,obs);
            if(influence){
                std::array<float,rc::actions> logits{};
                std::copy_n(actor.output(),rc::actions,logits.begin());
                const auto probabilities=[](const float* x){
                    std::array<double,rc::actions> p{};double total=0;
                    const float top=*std::max_element(x,x+rc::actions);
                    for(int j=0;j<rc::actions;++j){p[j]=std::exp(double(x[j]-top));total+=p[j];}
                    for(auto& v:p)v/=total;
                    return p;
                };
                const auto p=probabilities(logits.data());
                auto sorted=logits;std::sort(sorted.rbegin(),sorted.rend());
                for(int probe=0;probe<4;++probe){
                    float x[rc::inputs];std::copy_n(obs,rc::inputs,x);
                    const int first=probe==1?50:35,last=probe==0?50:65;
                    if(probe<3)std::fill(x+first,x+last,0.f);
                    else for(int j=35;j<65;j+=5)std::reverse(x+j,x+j+5);
                    const int changed=decision(actor,x);const auto q=probabilities(actor.output());
                    double tv=0,straight=0,other=0;
                    for(int j=0;j<rc::actions;++j){tv+=std::abs(p[j]-q[j])*.5;if(j%5==2){straight+=p[j];other+=q[j];}}
                    const auto span=std::minmax_element(obs+first,obs+last);
                    out<<argv[i]<<','<<probe<<','<<selected<<','<<changed<<','<<sorted[0]-sorted[1]<<','<<tv<<','<<straight<<','<<other<<','<<*span.second-*span.first<<'\n';
                }
                continue;
            }
            std::fill(obs+35,obs+rc::inputs,0.f);
            out<<argv[i]<<','<<w.last_action<<','<<selected<<','<<decision(actor,obs)<<'\n';
            continue;
        }
        if(!stops){
            const auto f=t::dual_forecast::forecast(w.motor,larger_pond,qualified);
            if(!f.valid)throw std::runtime_error("no measured incoming course");
            for(int a=0;a<15;++a)out<<argv[i]<<','<<a<<','<<1000*f.held[a]<<','<<1000*f.pulse[a]<<'\n';
            continue;
        }
        const auto& b=w.motor.navigation.motion.body;const auto pose=t::snapshot(b);
        if(w.fault!=t::rate_chooser::Clearance || t::motion_wet_gap_m(larger_pond,b,pose)>0)throw std::runtime_error("stop failed to reproduce");
        for(int n=0;n<=t::stations;++n){
            const auto a=n?pose.spine_m[n-1]:b.position*ph::scale, end=n?pose.spine_m[n]:a;
            const double radius=n?.012:.011,earlier=t::footprint_wet_gap(larger_pond,a,end,radius);
            if(earlier>0.)continue;
            t::ProofTrace normal{},extra{};
            const auto gap=t::certify_capsule(larger_pond,a,end,radius,earlier,&normal);
            if(gap>0.)continue;
            const auto refined=t::certify_capsule<131072>(larger_pond,a,end,radius,earlier,&extra);
            out<<argv[i]<<','<<n<<','<<int(normal.reason)<<','<<normal.visits<<','<<int(extra.reason)<<','<<extra.visits<<','<<refined*1000<<'\n';
        }
    }
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 2;}}

#pragma once
#include "rl/flexible_tail_rate_chooser.h"
#include "nn/mlp_spec.h"
#include "core/checkpoint.h"

namespace cudarl::flexible_tail::request_duration {
namespace rc = rate_chooser;
constexpr int inputs = rc::inputs+3;
constexpr int choices = 3;
struct ClockState { int remaining=0, request=0; };
CUDARL_HD inline int ticks(int duration) { return 1<<duration; }
CUDARL_HD inline void features(const float* observation,int request,int remaining,float* out) {
    for(int j=0;j<rc::inputs;++j) out[j]=observation[j];
    out[rc::inputs]=float(request/rc::rate_count-1);
    out[rc::inputs+1]=rc::action_rate_deg_s(request)/8.f;
    out[rc::inputs+2]=float(remaining)/3.f;
}
CUDARL_HD inline int dispatch(ClockState& clock,int proposal,int duration) {
    if(!clock.remaining){clock.request=proposal;clock.remaining=ticks(duration);}
    --clock.remaining;
    return clock.request;
}
inline nn::MlpSpec spec(int outputs){return {{inputs,32,outputs},{nn::Activation::Tanh,nn::Activation::Identity}};}
inline void save(const std::string& path,uint64_t selector,const std::vector<float>& weights){
    checkpoint::Writer w;w.value<uint32_t>(0x31445552);w.value(selector);w.array(weights);
    checkpoint::write_atomic(path,w.data);
}
inline std::vector<float> load(const std::string& path,uint64_t selector){
    auto bytes=checkpoint::read(path);checkpoint::Reader r{bytes};
    if(r.value<uint32_t>()!=0x31445552 || r.value<uint64_t>()!=selector)
        throw std::runtime_error("Duration checkpoint does not match request selector");
    auto weights=r.array<float>(spec(choices).num_params());r.finish();
    if(int(weights.size())!=spec(choices).num_params() ||
       !std::all_of(weights.begin(),weights.end(),[](float x){return std::isfinite(x);}))
        throw std::runtime_error("Invalid chooser duration weights");
    return weights;
}
}

#pragma once
#include "nn/mlp_cpu.h"
#include <cmath>

namespace cudarl::split {
constexpr int speeds=3, turns=5, pairs=speeds*turns, features=32, inputs=65;
CUDARL_HD constexpr int width(bool split){return split?speeds+turns:pairs;}

// A frozen max over each row/column initializes the two independent heads.
// Subtracting the common maximum prevents losing a narrow greedy margin
// when forming joint scores. No joint residual survives in the split arm.
template<class T>
CUDARL_HD void compose(bool split,const T* prior,const T* corrections,T* joint){
    if(!split){
        for(int a=0;a<pairs;++a)joint[a]=prior[a]+corrections[a];
        return;
    }
    T speed[speeds],turn[turns],maximum=prior[0];
    for(int s=0;s<speeds;++s) speed[s]=prior[s*turns];
    for(int t=0;t<turns;++t) turn[t]=prior[t];
    for(int s=0;s<speeds;++s)for(int t=0;t<turns;++t){
        const T v=prior[s*turns+t];
        if(v>speed[s])speed[s]=v;
        if(v>turn[t])turn[t]=v;
        if(v>maximum)maximum=v;
    }
    for(int s=0;s<speeds;++s)speed[s]=(speed[s]-maximum)+corrections[s];
    for(int t=0;t<turns;++t)turn[t]=(turn[t]-maximum)+corrections[speeds+t];
    for(int s=0;s<speeds;++s)for(int t=0;t<turns;++t)joint[s*turns+t]=speed[s]+turn[t];
}

// The existing categorical loss clips one joint likelihood ratio. Its
// temperature-scaled derivative is summed over the opposite decision.
template<class T>
CUDARL_HD void pullback(bool split,const T* joint_grad,T* correction_grad){
    if(!split){
        for(int a=0;a<pairs;++a)correction_grad[a]=joint_grad[a];
        return;
    }
    for(int j=0;j<speeds+turns;++j)correction_grad[j]=0;
    for(int s=0;s<speeds;++s)for(int t=0;t<turns;++t){
        correction_grad[s]+=joint_grad[s*turns+t];
        correction_grad[speeds+t]+=joint_grad[s*turns+t];
    }
}

inline nn::MlpSpec trunk_spec(){return {{inputs,features},{nn::Activation::Tanh}};}
inline nn::MlpSpec readout(int outputs){return {{features,outputs},{nn::Activation::Identity}};}

struct Model {
    bool independent=false;
    std::vector<float> parent,weights;
    void validate() const {
        const auto ok=[](float x){return std::isfinite(x);};
        if(parent.size()!=size_t(trunk_spec().num_params()+readout(pairs).num_params()) ||
           weights.size()!=size_t(readout(width(independent)).num_params()) ||
           !std::all_of(parent.begin(),parent.end(),ok)||!std::all_of(weights.begin(),weights.end(),ok))
            throw std::runtime_error("Invalid chooser readout");
    }
};

struct CpuActor {
    bool independent;
    nn::CpuMlp<float> trunk{trunk_spec()},prior{readout(pairs)},heads;
    std::vector<float> scores;
    explicit CpuActor(const Model& m):independent(m.independent),heads(readout(width(independent))){
        m.validate();
        const auto mid=m.parent.begin()+trunk_spec().num_params();
        trunk.params().assign(m.parent.begin(),mid);
        prior.params().assign(mid,m.parent.end());
        heads.params()=m.weights;
    }
    void forward(const float* obs,int batch){
        trunk.forward(obs,batch);
        prior.forward(trunk.output(),batch);heads.forward(trunk.output(),batch);
        scores.resize(batch*pairs);
        for(int i=0;i<batch;++i){
            const auto* base=prior.output()+i*pairs;
            for(int j=0;j<pairs;++j)if(!std::isfinite(base[j]))throw std::runtime_error("Nonfinite frozen score");
            compose(independent,base,heads.output()+i*width(independent),scores.data()+i*pairs);
        }
    }
    const float* output()const{return scores.data();}
};

// Private research schema. The live 15-output loader must reject it.
constexpr uint32_t magic=0x31504853u;
inline void save(const std::string& file,const Model& m,uint64_t motor,uint64_t map,uint64_t forecast) {
    m.validate();
    checkpoint::Writer w;
    w.value(magic);w.value<uint32_t>(1);w.value<uint32_t>(m.independent);
    w.value(motor);w.value(map);w.value(forecast);
    w.array(m.parent);w.array(m.weights);
    checkpoint::write_atomic(file,w.data);
}
inline Model load(const std::string& file,uint64_t motor,uint64_t map,uint64_t forecast){
    const auto bytes=checkpoint::read(file);
    checkpoint::Reader r{bytes};
    if(r.value<uint32_t>()!=magic||r.value<uint32_t>()!=1)throw std::runtime_error("Wrong split chooser version");
    const auto kind=r.value<uint32_t>();
    if(kind>1||r.value<uint64_t>()!=motor||r.value<uint64_t>()!=map||r.value<uint64_t>()!=forecast)
        throw std::runtime_error("Wrong split chooser bindings");
    Model m{kind==1,r.array<float>(trunk_spec().num_params()+readout(pairs).num_params()),r.array<float>(readout(pairs).num_params())};
    r.finish();m.validate();return m;
}
} // namespace cudarl::split

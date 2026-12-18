// Reuse the archived replay, including the original sample and reward checks.
// Rename only its standalone entry point to keep the original diagnostic intact.
#define main original_forks_main
#include "novel-water-forks.cpp"
#undef main

namespace {
struct Captured {
    Row key;
    int mask, preferred;
    Observation observation;
};
constexpr int decision_count=2134;
std::vector<Captured> capture(const fs::path& training,const fs::path& folder,
                              const char* gait_path,const char* motor_path,uint64_t motor_hash) {
    auto gait=ft::read_navigation_weights(gait_path,ft::NavigationMode::Gait);
    auto motor=ft::steering::read_model(motor_path);
    auto packed=motor.weights;
    packed.insert(packed.end(),motor.frozen_skip.begin(),motor.frozen_skip.end());
    init(gait,packed,decision_count);
    std::vector<Model> policies;
    for(int i=0;i<4;++i)policies.emplace_back(training,i,motor_hash);
    auto input=read_inputs(training);
    auto forks=recover(input,policies,folder);
    std::vector<World> worlds;
    for(const auto& f:forks)worlds.push_back(f.w);
    reset_states(worlds);
    std::vector<Observation> obs;
    observe(obs);
    std::vector<Captured> rows;
    for(size_t i=0;i<forks.size();++i){
        auto& f=forks[i];float lp[M];
        policies[f.key.batch].predict(obs[i],lp);
        check(err(f.pStraight,std::exp(lp[12]))<1.e-6f && err(f.pTurn,std::exp(lp[f.turn]))<1.e-6f,
              "Recomputed observations mismatch");
        rows.push_back({f.key,f.eligible,f.turn,obs[i]});
    }
    return rows;
}

void score(sp::CpuActor& actor,const Observation& input,int preferred,std::ostream& out) {
    actor.forward(input.x,1);
    float logits[M],lp[M];
    for(int i=0;i<M;++i)logits[i]=2*actor.output()[i];
    rl::log_softmax(logits,M,lp);
    const int best=int(std::max_element(logits,logits+M)-logits);
    out<<','<<best<<','<<std::exp(lp[2])+std::exp(lp[7])+std::exp(lp[12])
       <<','<<std::exp(lp[12])<<','<<std::exp(lp[preferred]);
}
}

int main(int argc,char** argv)try {
    check(argc==7,"Expected gait, motor 88, long-memory training, cache, candidate and output directory");
    const fs::path training=argv[3],cache=argv[4],folder=argv[6];
    const auto motor_hash=cp::checksum(cp::read(argv[2]));
    auto load_actor=[&](const fs::path& path){
        auto model=sp::load(path.string(),motor_hash,ft::distant_map::identity,ft::dual_forecast::identity);
        check(model.independent,"Expected split chooser");
        return sp::CpuActor(model);
    };
    auto initial=load_actor(training/"actor-0.bin"),prior=load_actor(training/"actor-16.bin"),candidate=load_actor(argv[5]);
    std::vector<sp::CpuActor> collectors;
    for(int b=0;b<4;++b)collectors.push_back(load_actor(training/("actor-"+std::to_string(4*b)+".bin")));
    check(!fs::exists(folder),"Will not overwrite existing output");
    fs::create_directories(folder);
    std::vector<Captured> rows;
    if(!fs::exists(cache)){
        rows=capture(training,folder,argv[1],argv[2],motor_hash);
        cp::Writer writer;
        writer.value(motor_hash);
        writer.array(rows);
        cp::write_atomic(cache.string(),writer.data);
    } else {
        const auto bytes=cp::read(cache.string());
        cp::Reader reader{bytes};
        check(reader.value<uint64_t>()==motor_hash,"Cache motor mismatch");
        rows=reader.array<Captured>(decision_count);reader.finish();
    }
    check(rows.size()==decision_count,"Wrong observation count");
    std::ofstream out(folder/"scores.csv");
    out.exceptions(std::ios::failbit|std::ios::badbit);
    out<<"batch,lane,slot,mask,preferred";
    for(const auto* name:{"collecting","initial","prior","candidate"})
        for(const auto* field:{"best","straight","straight12","preferred"})
            out<<','<<name<<'_'<<field;
    out<<'\n'<<std::setprecision(10);
    for(const auto& r:rows){
        check(r.key.batch>=0 && r.key.batch<4 && r.preferred>=0 && r.preferred<M,"Invalid observation metadata");
        out<<r.key.batch+1<<','<<r.key.lane<<','<<r.key.slot<<','<<r.mask<<','<<r.preferred;
        for(auto* actor:{&collectors[r.key.batch],&initial,&prior,&candidate})
            score(*actor,r.observation,r.preferred,out);
        out<<'\n';
    }
    out.close();
    return 0;
}catch(const std::exception& e){ std::cerr<<e.what()<<std::endl;return 1; }

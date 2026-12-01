#include "fork_motion.h"
// Check all two-decision plans whose first action physically reaches the next decision.
int main(int argc,char** argv){try{
    if(argc!=7)throw std::runtime_error("MANIFEST GAIT MOTOR PARENT CANDIDATE OUTPUT");
    const auto cases=entries(argv[1]);const auto gait=t::read_navigation_weights(argv[2],t::NavigationMode::Gait);
    int pm,cm;const auto parent=c::read_weights(argv[4],&pm),candidate=c::read_weights(argv[5],&cm);
    if(pm!=2||cm!=4)throw std::runtime_error("Policies differ");
    const auto model=t::steering::read_model(argv[3]);auto motor=model.weights;motor.insert(motor.end(),model.frozen_skip.begin(),model.frozen_skip.end());
    if(fs::exists(argv[6]))throw std::runtime_error("Output must be unused");
    std::ofstream out(argv[6]);out.exceptions(std::ios::badbit|std::ios::failbit);
    out<<"id,first,second,guard,live_seconds,physical_pass,pass_end15,min_gap_mm,end_gap_mm,mean_rolling_mm_s,max_stall_controls,first_autonomous_action\n"<<std::setprecision(11);
    const auto start=std::chrono::steady_clock::now();
    for(const auto& e:cases){
        const bool cand=e.owner=="candidate";const float* policy=cand?candidate.data():parent.data();
        for(int a=0;a<15;++a){
            auto w=e.world;Result before{};
            tick(w,before,a,3,0,cand?4:2,gait.data(),motor.data(),policy,larger_pond);
            if(w.fault)continue;
            for(int b=0;b<15;++b){
                auto live=w;auto r=before;
                tick(live,r,b,3,1,cand?4:2,gait.data(),motor.data(),policy,larger_pond);
                for(int d=2;d<50&&!r.fault;++d)tick(live,r,b,1,d,cand?4:2,gait.data(),motor.data(),policy,larger_pond);
                if(r.fault!=0&&r.fault!=2)throw std::runtime_error("Unexpected numerical fault");
                out<<e.id<<','<<a<<','<<b<<','<<r.fault<<','<<r.steps/800.<<','<<pass(r,1)<<','<<(pass(r,1)&&r.end_gap>=.015)<<','<<r.min_gap*1000<<','<<r.end_gap*1000<<','<<1000*r.speed_integral/(r.steps/800.)<<','<<r.max_stall<<','<<r.first_free<<'\n';
                if(std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()>180)throw std::runtime_error("Two-action reference timeout");
            }
        }out.flush();
    }
    return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}

#include "fork_motion.h"
#include <thread>
#include <mutex>
#include <atomic>

int main(int argc,char** argv){
    try {
        if(argc!=9)throw std::runtime_error("MANIFEST GAIT MOTOR PARENT CANDIDATE OUTPUT WALL_SECONDS THREADS");
        const auto start=std::chrono::steady_clock::now();
        const int cap=std::stoi(argv[7]),threads=std::stoi(argv[8]);
        if(cap<=0||cap>1800||threads<=0||threads>64)throw std::runtime_error("Invalid budget");
        const auto cases=entries(argv[1]); int pm=0,cm=0;
        const auto parent=c::read_weights(argv[4],&pm),candidate=c::read_weights(argv[5],&cm);
        if(pm!=2||cm!=4)throw std::runtime_error("Policy mode mismatch");
        const auto gait=t::read_navigation_weights(argv[2],t::NavigationMode::Gait);
        const auto model=t::steering::read_model(argv[3]);auto motor=model.weights;
        motor.insert(motor.end(),model.frozen_skip.begin(),model.frozen_skip.end());
        const fs::path output=argv[6];if(fs::exists(output))throw std::runtime_error("Output must be unused");
        std::ofstream rows(output);rows.exceptions(std::ios::badbit|std::ios::failbit);write_header(rows);
        const int total=int(cases.size())*branch_count;
        std::vector<Result> results(total);
        std::atomic<int> next{0},complete{0};std::atomic<bool> timeout{false};
        std::mutex failure_mutex; std::string failure;
        auto seconds=[&](){return std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();};
        auto work=[&](){
            try{
                for(;;){
                    const int k=next.fetch_add(1);if(k>=total||timeout.load())return;
                    const auto& e=cases[k/branch_count];const bool active=e.owner=="candidate";
                    auto w=e.world;auto& result=results[k];const auto* policy=active?candidate.data():parent.data();
                    for(int d=0;d<50 && !result.fault;++d){
                        if(seconds()>cap){timeout=true;return;}
                        tick(w,result,k%15,k%branch_count/15,d,active?4:2,gait.data(),motor.data(),policy,larger_pond);
                    }
                    if(result.fault && result.fault!=2)throw std::runtime_error("Unexpected CPU fault at "+e.id);
                    ++complete;
                }
            }catch(const std::exception& e){std::lock_guard<std::mutex> lock(failure_mutex);failure=e.what();timeout=true;}
        };
        std::vector<std::thread> pool;for(int i=0;i<threads;++i)pool.emplace_back(work);
        for(auto& th:pool)th.join();
        uint64_t attempted=0,accepted=0;
        for(int k=0;k<total;++k){const auto& z=results[k];if(!z.steps)continue;
            write_row(rows,cases[k/branch_count],z,k%branch_count/15,k%15);attempted+=z.attempted;accepted+=z.steps;}
        std::ofstream summary(output.string()+".json");
        summary<<"{\"states\":"<<cases.size()<<",\"branches_completed\":"<<complete.load()<<",\"branches_expected\":"<<total
               <<",\"threads\":"<<threads<<",\"attempted_substeps\":"<<attempted<<",\"accepted_substeps\":"<<accepted
               <<",\"elapsed_s\":"<<seconds()<<",\"timeout\":"<<int(timeout.load())<<",\"optimizer_updates\":0}\n";
        if(!failure.empty())throw std::runtime_error(failure);
        if(complete.load()!=total)throw std::runtime_error("CPU reference timed out");
        std::cout<<total<<" authoritative CPU branches in "<<seconds()<<" s\n";
        return 0;
    }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}

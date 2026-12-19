#include "fork_motion.h"
#include <deque>

struct Node {World world;std::string prefix;};
int main(int argc,char** argv){try{
    if(argc!=5)throw std::runtime_error("MANIFEST GAIT MOTOR OUTPUT_DIRECTORY");
    const auto cases=entries(argv[1]);const auto gait=t::read_navigation_weights(argv[2],t::NavigationMode::Gait);
    const auto model=t::steering::read_model(argv[3]);auto motor=model.weights;
    motor.insert(motor.end(),model.frozen_skip.begin(),model.frozen_skip.end());
    fs::path root=argv[4];if(!fs::create_directory(root))throw std::runtime_error("Keep prior results; use new directory");
    std::ofstream work(root/"edges.csv"),table(root/"cases.csv");
    work.exceptions(std::ios::badbit|std::ios::failbit);table.exceptions(std::ios::badbit|std::ios::failbit);
    work<<std::setprecision(11)<<"id,decision_layer,prefix,action,survived_to_next_decision,accepted_substeps,terminal_guard,terminal_course_target_deg,end_gap_mm\n";
    table<<"id,layers_explored,expanded_action_edges,physically_stopped,unexpanded_at_cap,all_options_exhausted,longest_survival_s,longest_sequence,unexpanded_sequence\n"<<std::setprecision(11);
    const auto start=std::chrono::steady_clock::now();
    for(const auto& e:cases){
        std::deque<Node> queue;queue.push_back({e.world,""});
        constexpr int edge_cap=2500,depth_cap=5;
        int explored=0,stopped=0,depth=0,unexpanded=0;
        uint64_t longest=0;std::string path,witness;
        while(!queue.empty()&&!unexpanded){
            const auto node=std::move(queue.front());queue.pop_front();
            const int layer=int(std::count(node.prefix.begin(),node.prefix.end(),'.'))+(node.prefix.empty()?0:1)+1;
            if(layer>depth_cap||explored+15>edge_cap){
                unexpanded=int(queue.size())+1;
                // Save one possible continuing trajectory for a subsequent witness study.
                witness=node.prefix;
                break;
            }
            depth=layer;
            for(int a=0;a<15;++a){
                auto w=node.world;const std::string seq=node.prefix.empty()?std::to_string(a):node.prefix+"."+std::to_string(a);
                if(!c::accept(w,a))throw std::runtime_error("Invalid tree branch "+e.id);
                int accepted=0;
                for(int i=0;i<10&&!w.fault;++i){const auto r=c::advance(w,gait.data(),motor.data(),larger_pond,4);accepted+=r.accepted_substeps;}
                if(w.fault!=0&&w.fault!=c::Clearance)throw std::runtime_error("Unexpected tree fault");
                if(!w.fault&&(!c::ready(w)||accepted!=640))throw std::runtime_error("Incomplete decision");
                const auto terminal=w.fault?t::snapshot(w.motor.navigation.motion.body):w.pose;
                const double gap=t::submerged_gap_m(larger_pond,w.motor.navigation.motion.body,terminal);
                const auto samples=w.accepted_substeps-e.world.accepted_substeps;
                if(samples>longest){longest=samples;path=seq;}
                work<<e.id<<','<<layer<<','<<seq<<','<<a<<','<<int(!w.fault)<<','<<accepted<<','<<w.fault<<','<<deg(w.motor.navigation.motion.request.heading)<<','<<1000.*gap<<'\n';
                ++explored;if(w.fault)++stopped;else queue.push_back({w,seq});
            }
            if(std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()>120)throw std::runtime_error("Control-tree process wall cap");
        }
        table<<e.id<<','<<depth<<','<<explored<<','<<stopped<<','<<unexpanded<<','<<int(!unexpanded)<<','<<longest/800.<<','<<path<<','<<witness<<'\n';
    }
    std::cout<<cases.size()<<" bounded action trees; zero optimizer updates\n";return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}

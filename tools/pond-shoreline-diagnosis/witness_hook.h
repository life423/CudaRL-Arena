// Compiled only into the offline 180 s witness replay executable.
namespace witness {
struct Request {
    int at=0, hold=0, action=0, original=0, applied=0;
    int inherited_stall=0, first_disqualified_control=0;
    int second_action=-1;
    fs::path checkpoint;
    int intervene(const chooser::World& world,int control,int greedy,int current_stall_controls) {
        if(control<at || control>=at+hold*chooser::decision_controls)return greedy;
        if(control==at) {
            inherited_stall=current_stall_controls;
            const auto bytes=cudarl::checkpoint::read(checkpoint.u8string());
            cudarl::checkpoint::Reader reader{bytes};
            if(reader.value<uint32_t>()!=1)throw std::runtime_error("Unknown witness checkpoint");
            const auto saved=reader.value<chooser::World>();reader.finish();
            const auto& a=saved.motor.navigation.motion;
            const auto& b=world.motor.navigation.motion;
            // Different executables may leave different struct padding. Compare the live physical
            // values, clock, servo, gait history and complete actual policy input at the handoff.
            float before[chooser::inputs]{},again[chooser::inputs]{};
            chooser::observe(saved,larger_pond,before);
            chooser::observe(world,larger_pond,again);
            if(greedy!=original || a.controls!=b.controls ||
               std::memcmp(&a.body,&b.body,sizeof(b.body)) ||
               std::memcmp(a.history,b.history,sizeof(b.history)) ||
               std::memcmp(saved.motor.targets,world.motor.targets,sizeof(world.motor.targets)) ||
               saved.motor.applied_offset!=world.motor.applied_offset ||
               std::memcmp(before,again,sizeof(before)))throw std::runtime_error("Different native handoff state: "+checkpoint.string());
        }
        ++applied;
        return second_action>=0 && applied==2 ? second_action : action;
    }
};
inline thread_local Request* active=nullptr;
struct Scope {
    explicit Scope(Request& r){active=&r;}
    ~Scope(){active=nullptr;}
};
template<class Run> void verify_branches(const fs::path& out,const char* name,Run&& run) {
    std::ifstream plans(out.string()+".witness.tsv");
    if(!plans)throw std::runtime_error("Missing witness plan");
    std::ofstream result;
    std::string scenario,file,line;
    Request r;
    int tried=0;
    while(std::getline(plans,line)) {
        if(line.empty())continue;
        std::istringstream fields(line);
        if(!(fields>>scenario>>r.at>>r.hold>>r.action>>r.original>>file)) throw std::runtime_error("Malformed witness plan");
        r.second_action=-1;
        fields>>r.second_action;
        if(scenario!=name)continue;
        const bool two_step=r.hold==2 && r.second_action>=0 && r.second_action<15;
        const bool constant=r.second_action==-1 && (r.hold==1 || r.hold==3 || r.hold==10);
        if(++tried>45 || r.at<=0 || r.at%40 || (!two_step && !constant) ||
           r.action<0 || r.action>=15)throw std::runtime_error("Out of diagnostic witness budget");
        if(!result.is_open()){
            result.exceptions(std::ios::badbit|std::ios::failbit);
            result.open(out/(scenario+".witness.csv"));
            result<<std::setprecision(11)<<"case,control,hold,action,original,applied,pass,original_scoring_pass,fault,attempted_substeps,accepted_substeps,unique_cells,mean_mm_s,minimum_gap_mm,stall_controls,depth_error_mm,tilt_deg,near_s,first_exit_s,inherited_stall_controls,first_disqualified_control,second_action\n";
        }
        r.checkpoint=file;r.applied=0;r.inherited_stall=0;r.first_disqualified_control=0;
        Scope scope(r);ShoreVisit shore;
        const auto c=run(shore);
        const bool pass=c.pass && c.fault==0 && c.max_stall_controls<=407 && c.accepted==144000 &&
            c.attempted==144000 && c.min_gap_m>0 && r.applied==r.hold;
        if(!r.applied || (c.fault!=0 && c.fault!=chooser::Clearance))
            throw std::runtime_error("Witness did not reach its declared fork or had a numerical fault");
        result<<scenario<<','<<r.at<<','<<r.hold<<','<<r.action<<','<<r.original<<','<<r.applied<<','<<pass<<','<<c.pass
              <<','<<c.fault<<','<<c.attempted<<','<<c.accepted<<','<<c.visited.size()<<','
              <<(c.measured_windows?2000.*c.path_m/c.measured_windows:0.)<<','<<1000.*c.min_gap_m<<','<<c.max_stall_controls
              <<','<<1000.*c.max_depth_error_m<<','<<c.max_tilt_deg<<','<<c.perimeter_controls/50.<<','<<shore.first_exit_s<<','
              <<r.inherited_stall<<','<<r.first_disqualified_control<<','<<r.second_action<<'\n';
        if(pass)break;
    }
}
}

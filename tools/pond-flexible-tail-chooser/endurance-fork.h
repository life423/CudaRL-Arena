// Offline-only fork points for the original split-chooser evaluator. Compiled
// in the diagnostic build directory. No edits to training, physics or Godot.
namespace fork_test {
constexpr int final_control=75520, first_control=73520, stride=40;
static_assert(stride==chooser::decision_controls && samples_per_second==800);
struct State {
    chooser::World world;
    Case row;
    VisitTracker coverage;
    V motionStart;
    int motionControl;
    float bearing;
    double gap;
    int original;
};
struct Probe {
    const State* entry;
    int action;
    int choices=0, next=-1;
    int queries=0, closest=0;
    double minGap, immediate=0, speedAfter=0;
    double minShore;
    std::ostringstream path;
    explicit Probe(const State& s,int a):entry(&s),action(a),minGap(s.gap),minShore(s.gap){path<<std::setprecision(10);}
};
std::vector<State> states;
thread_local Probe* test=nullptr;
struct Gap {
    double operator()(const cudarl::pond_geometry_v1::Parameters& pond,const physics::BodyState& body,const tail::Snapshot& pose) const {
        const double value=tail::NativeSubstepClearance{}(pond,body,pose);
        if(test){
            ++test->queries;
            if(value<test->minShore)
                test->minShore=std::min(test->minShore,tail::shoreline_clearance_m(pond,body,pose));
            if(value<test->minGap){test->minGap=value;test->closest=test->queries;}
        }
        return value;
    }
};
void restore(chooser::World& w,Case& row,VisitTracker& tracker,V& motion,int& tick,float& bearing){
    if(!test)return;
    const auto& saved=*test->entry;
    w=saved.world;row=saved.row;tracker=saved.coverage;motion=saved.motionStart;
    tick=saved.motionControl;bearing=saved.bearing;
}
void record(const chooser::World& w,const Case& row,int choice,int selected,double gap){
    if(!test)return;
    const auto& body=w.pose;
    test->path<<row.complete_controls<<','<<double(row.accepted)/samples_per_second<<','
        <<body.com_m.x<<','<<body.com_m.z<<','<<1000*gap<<','<<physics::norm(body.com_velocity_m_s)*1000
        <<','<<choice<<','<<selected<<','<<row.visited.size()<<','<<row.fault<<'\n';
}
int at_decision(const chooser::World& w,const Case& row,const VisitTracker& tracker,V start,int tick,
                float bearing,double gap,int choice){
    if(!test){
        if(row.complete_controls>=first_control)
            states.push_back({w,row,tracker,start,tick,bearing,gap,choice});
        return choice;
    }
    const auto& state=*test->entry;
    if(row.complete_controls!=state.row.complete_controls+stride*test->choices ||
       (!test->choices && (choice!=state.original||gap!=state.gap)))
        throw std::runtime_error("Fork state mismatch");
    if(test->choices==1){
        test->next=choice;
        test->immediate=gap*1000.;
        test->speedAfter=physics::norm(w.pose.com_velocity_m_s)*1000.;
    }
    const int selected=test->choices++==0?test->action:choice;
    record(w,row,choice,selected,gap);
    return selected;
}
} // namespace fork_test

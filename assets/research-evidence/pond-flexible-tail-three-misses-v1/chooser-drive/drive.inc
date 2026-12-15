struct Interval {
    double min_mm=1e9,min_positive_mm=1e9;
    int checked=0,near=0;
};
Interval observed;
void sample_gap(const physics::BodyState& b,const tail::Snapshot& pose,float guard){
    const double mm=1000.*tail::shoreline_clearance_m(larger_pond,b,pose);
    if((mm<=0)!=(guard<=0))throw std::runtime_error("Native guard mismatch");
    ++observed.checked;observed.min_mm=std::min(observed.min_mm,mm);
    if(mm>0){observed.min_positive_mm=std::min(observed.min_positive_mm,mm);observed.near+=int(mm<=20);}
}
void inspect(Models& m,World w,const fs::path& dir){
    auto param=[](const char* key){return std::stoi(std::getenv(key));};
    const int entry=param("INDEX"),command=param("ACTION"),pulse=param("PULSE");
    const int replace_at=param("REPLACE_AT"),replacement=param("REPLACEMENT");
    Net actor(chooser::actor_spec());actor.params()=m.policy;
    prefix_to(m,w,actor,640);
    for(int i=0;i<entry;++i)advance_interval(w,(pulse&&i)?command/5*5+2:command,m);
    if(w.fault||w.accepted_substeps!=(entry+1)*640||!chooser::ready(w))throw std::runtime_error("Bad decision fork");
    auto actions=output(dir/"actions.csv","decision,elapsed_s,x,z,gap_mm,speed_mm_s,chosen,applied,applied_probability,steps,interval_min_mm,min_positive_mm,end_gap_mm,end_x,end_z,travel_mm,near_s,fault");
    auto probs=output(dir/"probabilities.csv","decision,action,probability,held_input,pulse_input");
    std::string labels="decision";for(int j=0;j<chooser::inputs;++j)labels+=",obs"+std::to_string(j);
    auto inputs=output(dir/"inputs.csv",labels.c_str());
    for(int i=0;i<30&&!w.fault;++i){
        float obs[chooser::inputs],logs[chooser::actions];int chosen=greedy_action(actor,w,obs);
        cudarl::rl::log_softmax(actor.output(),chooser::actions,logs);
        inputs<<i;for(float value:obs)inputs<<','<<value;inputs<<'\n';
        for(int a=0;a<chooser::actions;++a)probs<<i<<','<<a<<','<<exp(double(logs[a]))<<','<<obs[35+a]<<','<<obs[50+a]<<'\n';
        int applied=i==replace_at?replacement:chosen;
        const auto before=w.pose.com_m;const int steps=w.accepted_substeps;const double gap=gap_mm(w);
        actions<<i<<','<<i*.8<<','<<before.x<<','<<before.z<<','<<gap<<','<<1000*physics::norm(velocity(w))
            <<','<<chosen<<','<<applied<<','<<exp(double(logs[applied]));
        observed={};tail::inspect_pose=sample_gap;
        advance_interval(w,applied,m);tail::inspect_pose=nullptr;
        const int elapsed=int(w.accepted_substeps)-steps;
        if(observed.checked!=elapsed+int(w.fault==2)||(!w.fault&&elapsed!=640)||(w.fault&&w.fault!=2))
            throw std::runtime_error("Incomplete or invalid trajectory");
        actions<<','<<elapsed<<','<<observed.min_mm<<','<<observed.min_positive_mm<<',';
        if(!w.fault)actions<<gap_mm(w);
        actions<<','<<w.pose.com_m.x<<','<<w.pose.com_m.z<<','<<1000*physics::norm(horizontal(w.pose.com_m-before))
            <<','<<observed.near/800.<<','<<w.fault<<'\n';
    }
}
}
int main(int argc,char** argv){try{return fresh::study(argc,argv);}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}

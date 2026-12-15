void inspect(Models& m,World w,const fs::path& dir){
    const int action=std::stoi(std::getenv("ACTION")), pulse=std::stoi(std::getenv("PULSE"));
    Net actor(chooser::actor_spec());actor.params()=m.policy;
    while(!w.fault && w.accepted_substeps<640){
        if(chooser::ready(w)){
            float obs[chooser::inputs];
            if(!chooser::accept(w,greedy_action(actor,w,obs)))throw std::runtime_error("Prefix rejected");
        }
        chooser::advance(w,m.gait.data(),m.packed_motor.data(),larger_pond,4);
    }
    if(w.fault||!chooser::ready(w)||w.accepted_substeps!=640)throw std::runtime_error("Invalid fork");
    const auto start=original(w);
    df::trial={};df::trial.active=true;df::trial.action=action;df::trial.pulse=pulse;
    const auto result=df::forecast(w.motor,larger_pond,true);const auto track=df::trial;df::trial.active=false;
    if(!result.valid)throw std::runtime_error("Missing baseline forecast");
    frames.clear();tail::inspect_pose=capture;
    auto run=replay(w,action,pulse,m.gait,m.packed_motor);tail::inspect_pose=nullptr;
    const int last=int(frames.size());
    if(run.fault!=2||last!=run.steps+1||last!=std::stoi(std::getenv("STOP_STEP")))throw std::runtime_error("Stop mismatch");
    auto path=output(dir/"path.csv","step,time_s,forecast_x_m,forecast_y_m,forecast_z_m,actual_x_m,actual_y_m,actual_z_m,xz_error_mm");
    auto audit=output(dir/"clearance.csv","step,time_s,grid,forecast_mm,full_state_mm,native_guard_mm,tail_only_mm");
    for(int n=0;n<=19200;++n){
        const auto g=n?project(start,track,n):start;
        if(n>last && n%640)continue;
        path<<n<<','<<n/800.<<','<<g.com.x<<','<<g.com.y<<','<<g.com.z;
        if(n>last){path<<",,,,\n";continue;}
        const auto b=n?frames[n-1].body:w.motor.navigation.motion.body;
        const auto pose=n?frames[n-1].pose:w.pose;
        const double err=1000*std::hypot(double(g.com.x)-pose.com_m.x,double(g.com.z)-pose.com_m.z);
        path<<','<<pose.com_m.x<<','<<pose.com_m.y<<','<<pose.com_m.z<<','<<err<<'\n';
        if(n%40 && n!=1 && n!=last)continue;
        const double full=tail::shoreline_clearance_m(larger_pond,b,pose);
        const double guard=n?frames[n-1].guard:tail::motion_wet_gap_m(larger_pond,b,pose);
        if((full<=0)!=(guard<=0))throw std::runtime_error("Whole-state sign mismatch");
        const double hybrid=n?certified(w,swap_one(g,frames[n-1],w.motor.navigation.motion.body.orientation,3)):full;
        audit<<n<<','<<n/800.<<','<<(n%640==0)<<','<<1000.*certified(w,g)<<','<<1000.*full<<','<<1000.*guard<<','<<1000.*hybrid<<'\n';
    }
    std::cout<<"baseline_mm="<<1000.*(pulse?result.pulse[action]:result.held[action])<<" rejected_step="<<last<<"\n";
}
}
int main(int argc,char** argv){try{return fresh::study(argc,argv);}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}

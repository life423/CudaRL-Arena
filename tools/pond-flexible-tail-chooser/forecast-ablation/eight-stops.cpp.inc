namespace fresh {
Pose forecast_pose(const World& w,const Shape& s,V com,float theta){
    Pose p{w.motor.navigation.motion.body,w.pose,0};
    auto q=physics::axis_rotation({0,1,0},theta);
    p.body.position=(com+q.rotate(s[0]))/physics::scale;
    for(int j=1;j<points;++j)p.shape.spine_m[j-1]=com+q.rotate(s[j]);
    p.shape.com_m=com;
    return p;
}
void diagnose(Models& m,World w,const fs::path& dir){
    const int tick=std::stoi(std::getenv("DIAG_TICK")),action=std::stoi(std::getenv("DIAG_ACTION"));
    const bool pulse=std::stoi(std::getenv("DIAG_PULSE"))!=0;
    Net actor(chooser::actor_spec());actor.params()=m.policy;
    while(w.accepted_substeps<tick*640&&!w.fault){
        if(chooser::ready(w)){float obs[chooser::inputs];if(!chooser::accept(w,greedy_action(actor,w,obs)))throw std::runtime_error("Prefix request");}
        chooser::advance(w,m.gait.data(),m.packed_motor.data(),larger_pond,4);
    }
    if(!chooser::ready(w)||w.fault||w.accepted_substeps!=tick*640)throw std::runtime_error("Fork mismatch");
    const auto beat=read_beat("assets/research-evidence/pond-flexible-tail-sweep-v1/qualified/calibration/beat.txt");
    const auto phase=match(w,beat);const auto init=shape(w);
    const Pose start{w.motor.navigation.motion.body,w.pose,float(tail::motion_wet_gap_m(larger_pond,w.motor.navigation.motion.body,w.pose))};
    df::Trial forecasts[2];float reference=0;
    for(int i=0;i<2;++i){
        df::trial={};df::trial.active=true;df::trial.model=i;df::trial.action=action;df::trial.pulse=pulse;
        const auto f=df::forecast(w.motor,larger_pond,true);forecasts[i]=df::trial;df::trial.active=false;
        if(!f.valid)throw std::runtime_error("Unavailable forecast");
        if(i==0)reference=1000*(pulse?f.pulse[action]:f.held[action]);
    }
    samples.clear();tail::inspect_pose=capture;
    const auto r=replay(w,action,pulse,m.gait,m.packed_motor);tail::inspect_pose=nullptr;
    int stop=int(samples.size());
    if(r.fault!=2||r.steps!=std::stoi(std::getenv("DIAG_STEPS"))||stop!=r.steps+1)throw std::runtime_error("Native stop mismatch");
    auto out=output(dir/"geometry.csv","source,step,horizon_s,nominated,whole_mm,head_mm,tail_mm,limiting_link,head_proof,tail_proof,broad_mm,com_x,com_z,head_x,head_z,tip_x,tip_z,head_surface_mm,tail_surface_mm,surface_link,head_witness_x,head_witness_z,tail_witness_x,tail_witness_z,guard_mm");
    emit(out,"actual",0,start,true);
    for(int n=40;n<stop;n+=40)emit(out,"actual",n,samples[n-1],true);
    emit(out,"actual",stop,samples.back(),true);
    double sweep_min=gap_mm(w);
    for(int i=0;i<2;++i){
        auto project=[&](int n){
            const int j=(n-1)/640;
            const float u=(n-j*640)/640.f;
            const auto& track=forecasts[i].points;
            const auto from=j?track[j-1].com:w.pose.com_m;
            const auto yaw=j?track[j-1].body:0.f;
            const auto to=track[j]; const bool knot=n%640==0;
            // Preserve each forecast's original arithmetic, including its endpoint interpolation.
            const auto com=i==0&&knot?to.com:from+(to.com-from)*u;
            const auto theta=i==0&&knot?to.body:yaw+u*remainderf(to.body-yaw,2*tail::pi);
            const float t=(n%40==0)?(n/40)*.05f:n/800.f;
            return forecast_pose(w,i?prediction_shape(init,beat,phase,t):init,com,theta);
        };
        const char* name=i?"sweep":"current";
        emit(out,name,0,start,true);
        const int stride=i?40:640;
        for(int n=stride;n<=19200;n+=stride){
            const auto p=project(n);
            const auto g=tail::shoreline_clearance_m(larger_pond,p.body,p.shape);
            if(i)sweep_min=std::min(sweep_min,1000.*g);
            emit(out,name,n,p,n<=stop||g<=0||(!i&&n==(forecasts[i].nominated+1)*640),!i&&n==(forecasts[i].nominated+1)*640);
        }
        // Extra terminal estimate, outside official forecast samples and warning calculations.
        const auto p=project(stop);
        emit(out,i?"sweep_at_stop":"current_at_stop",stop,p,true);
        const auto at_actual=transform(p,samples.back().shape.com_m,0);
        emit(out,i?"sweep_shape_at_actual_com":"current_shape_at_actual_com",stop,at_actual,true);
    }
    const auto near=[](double value,const char* archived){return std::abs(value-std::stod(std::getenv(archived)))<=.001;};
    if(!near(reference,"DIAG_CURRENT")||!near(sweep_min,"DIAG_SWEEP"))throw std::runtime_error("Forecast mismatch");
    std::cout<<std::setprecision(12)<<"accepted="<<r.steps<<" first_rejected="<<stop<<" current_mm="<<reference<<" sweep_mm="<<sweep_min<<" guard_mm="<<r.guard<<'\n';
}
}
int main(int argc,char** argv){try{return fresh::study(argc,argv);}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}

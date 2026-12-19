namespace fresh {
struct MeasuredGap { double tail_mm,guard_mm;int link; };
MeasuredGap measure(const Pose& p){
    Witness tail_gap;
    for(int j=0;j<tail::stations;++j){
        const auto hit=surface(p.shape.spine_m[j],p.shape.spine_m[j+1],.012,j);
        if(hit.gap<tail_gap.gap)tail_gap=hit;
    }
    return {1000*tail_gap.gap,1000*tail::shoreline_clearance_m(larger_pond,p.body,p.shape),tail_gap.link};
}
// In native geometry, head centre minus root is the rigid forward axis.
// These horizontal turn fixtures use a level head (verified on every sampled pose).
Shape use_orientation(const Shape& world,const physics::Q& actual,float& angle_error){
    const auto unit=[](V v){const float n=physics::norm(v);if(n<1e-7f)throw std::runtime_error("Degenerate frame");return v/n;};
    const auto front=unit(world[0]-world[1]);
    const auto side=unit(physics::cross(front,{0,1,0}));
    const auto up=physics::cross(side,front);
    const auto true_up=actual.rotate({0,1,0});
    if(std::abs(front.y)>.0001||physics::norm(true_up-V{0,1,0})>.0001)throw std::runtime_error("Nonplanar case needs roll information");
    const auto true_front=actual.rotate({1,0,0});
    angle_error=std::remainder(atan2f(-front.z,front.x)-atan2f(-true_front.z,true_front.x),2*tail::pi)*180/tail::pi;
    Shape out;
    for(int j=0;j<points;++j){const auto v=world[j];out[j]=actual.rotate({physics::dot(v,front),physics::dot(v,up),physics::dot(v,side)});}
    return out;
}
void diagnose(Models& m,World w,const fs::path& dir){
    const int action=std::stoi(std::getenv("DIAG_ACTION"));
    Net actor(chooser::actor_spec());actor.params()=m.policy;
    while(w.accepted_substeps<1920&&!w.fault){
        if(chooser::ready(w)){float obs[chooser::inputs];if(!chooser::accept(w,greedy_action(actor,w,obs)))throw std::runtime_error("Prefix request");}
        chooser::advance(w,m.gait.data(),m.packed_motor.data(),larger_pond,4);
    }
    if(!chooser::ready(w)||w.accepted_substeps!=1920||w.fault||action%5!=3)throw std::runtime_error("Fork mismatch");
    const auto beat=read_beat("assets/research-evidence/pond-flexible-tail-sweep-v1/qualified/calibration/beat.txt");
    const auto phase=match(w,beat);const auto init=shape(w);
    df::trial={};df::trial.active=true;df::trial.model=1;df::trial.action=action;
    const auto forecast=df::forecast(w.motor,larger_pond,true);const auto track=df::trial;df::trial.active=false;
    if(!forecast.valid)throw std::runtime_error("Unavailable forecast");
    samples.clear();tail::inspect_pose=capture;
    const auto r=replay(w,action,false,m.gait,m.packed_motor);tail::inspect_pose=nullptr;
    const int stop=int(samples.size());
    if(r.fault!=2||r.steps!=std::stoi(std::getenv("DIAG_STEPS"))||stop!=r.steps+1)throw std::runtime_error("Native stop mismatch");
    // Last complete root beat: successive positive-going rate crossings, each with an intervening negative half-cycle.
    std::vector<int> crossings;bool armed=false;float prev=w.motor.navigation.motion.body.velocity[6];int candidate=-1;
    for(int k=0;k<stop-1;++k){
        const float v=samples[k].body.velocity[6];
        if(v<-.02f){armed=true;candidate=-1;}
        if(armed && prev<=0&&v>0)candidate=k+1;
        if(armed&&candidate>0&&v>.02f){crossings.push_back(candidate);armed=false;}
        prev=v;
    }
    if(crossings.size()<2)throw std::runtime_error("Missing full beat");
    const int first=crossings[crossings.size()-2],last=crossings.back();
    auto rows=output(dir/"paired.csv","step,t_s,beat_start,beat_end,bearing_error_deg,actual_mm,at_true_com_mm,at_true_com_orientation_mm,at_pred_com_mm,at_pred_com_orientation_mm,actual_guard_mm,corrected_true_guard_mm,corrected_pred_guard_mm,actual_link,corrected_true_link");
    for(int n=1;n<=stop;++n){
        if(n%40 && n!=stop&&n!=first&&n!=last)continue;
        const auto& a=samples[n-1];const float t=n%40?n/800.f:(n/40)*.05f;
        const int j=(n-1)/640;const float u=(n-j*640)/640.f;
        const auto from=j?track.points[j-1].com:w.pose.com_m;
        const float yaw0=j?track.points[j-1].body:0;
        const auto to=track.points[j];const auto com=from+(to.com-from)*u;
        const float yaw=yaw0+u*remainderf(to.body-yaw0,2*tail::pi);
        auto offsets=prediction_shape(init,beat,phase,t);
        for(auto& point:offsets)point=rotate(point,yaw);
        float error=0;const auto aligned=use_orientation(offsets,a.body.orientation,error);
        // A rigid change of reference frame cannot change the predicted tail bend.
        for(int k=0;k<points;++k)for(int l=0;l<k;++l)
            if(std::abs(physics::norm(offsets[k]-offsets[l])-physics::norm(aligned[k]-aligned[l]))>1e-6f)
                throw std::runtime_error("Shape changed");
        const auto build=[&](const Shape& off,V origin){return forecast_pose(w,off,origin,0);};
        const auto truth=measure(a),baseline=measure(build(offsets,a.shape.com_m)),corrected=measure(build(aligned,a.shape.com_m));
        const auto raw=measure(build(offsets,com)),corrected_raw=measure(build(aligned,com));
        rows<<n<<','<<n/800.<<','<<(n==first)<<','<<(n==last)<<','<<error<<','<<truth.tail_mm<<','<<baseline.tail_mm<<','<<corrected.tail_mm<<','<<raw.tail_mm<<','<<corrected_raw.tail_mm<<','<<truth.guard_mm<<','<<corrected.guard_mm<<','<<corrected_raw.guard_mm<<','<<truth.link<<','<<corrected.link<<'\n';
    }
    std::cout<<"accepted="<<r.steps<<" first_rejected="<<stop<<" beat_steps="<<first<<".."<<last<<'\n';
}
}
int main(int argc,char** argv){try{return fresh::study(argc,argv);}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}

namespace fresh {
static std::vector<std::pair<Shape,V>> poses;
void save_pose(const physics::BodyState& body,const tail::Snapshot& pose,float){
    Shape pts;pts[0]=body.position*physics::scale;
    for(int k=1;k<points;++k)pts[k]=pose.spine_m[k-1];
    poses.emplace_back(pts,pose.com_m);
}
void view_data(Models& m,World w,const fs::path& dir){
    while(w.accepted_substeps<640&&!w.fault){
        if(chooser::ready(w)){Net actor(chooser::actor_spec());actor.params()=m.policy;float obs[chooser::inputs];chooser::accept(w,greedy_action(actor,w,obs));}
        chooser::advance(w,m.gait.data(),m.packed_motor.data(),larger_pond,4);
    }
    if(w.accepted_substeps!=640||!chooser::ready(w))throw std::runtime_error("Wrong scene start");
    const auto beat=read_beat("assets/research-evidence/pond-flexible-tail-sweep-v1/qualified/calibration/beat.txt");
    const auto phase=match(w,beat);const auto init=shape(w);
    std::ofstream out(dir/"replay.json");out.exceptions(std::ios::badbit|std::ios::failbit);out<<std::setprecision(9);
    const auto row=[&](double t,const Shape& s){
        out<<'['<<t;for(auto d:s)out<<','<<d.x*1000<<','<<d.z*1000;out<<']';
    };
    const auto project=[&](const Shape& s,V com,float theta){Shape p;for(int j=0;j<points;++j)p[j]=com+rotate(s[j],theta);return p;};
    out<<"{\"actual\":[";row(0,project(init,w.pose.com_m,0));
    tail::inspect_pose=save_pose;const auto actual=replay(w,4,false,m.gait,m.packed_motor);tail::inspect_pose=nullptr;
    if(poses.size()!=6115||actual.steps!=6114||actual.fault!=2)throw std::runtime_error("Unexpected end of swim");
    for(size_t k=1;k<=poses.size();++k)if(k%16==0||k==poses.size()){out<<',';row(k/800.,poses[k-1].first);}
    out<<']';
    for(int model=0;model<3;++model){
        const char* key=model==0?"current":model==1?"body":"sweep";
        out<<",\""<<key<<"\":[";row(0,project(init,w.pose.com_m,0));
        df::trial={};df::trial.active=true;df::trial.model=model>0;df::trial.action=4;
        if(!df::forecast(w.motor,larger_pond,true).valid)throw std::runtime_error("Invalid visual forecast");
        df::trial.active=false;V from=w.pose.com_m;float yaw=0;
        for(int j=0;j<10;++j){
            auto to=df::trial.points[j];
            const int count=model==2?16:1;
            for(int k=1;k<=count;++k){float u=float(k)/count,t=(j+u)*.8f;
                auto s=model==2?prediction_shape(init,beat,phase,t):init;
                out<<',';row(t,project(s,from+(to.com-from)*u,yaw+u*remainderf(to.body-yaw,2*tail::pi)));
            }
            from=to.com;yaw=to.body;
        }
        out<<']';
    }
    // Native submerged-bed heights in millimetres for the displayed location.
    out<<",\"map\":[";for(int iz=0;iz<=80;++iz)for(int ix=0;ix<=80;++ix){
        if(ix||iz)out<<',';out<<1000.*cudarl::pond_geometry_v1::sample(larger_pond,(360.+3*ix)*.001,(-390.+3*iz)*.001).height_m;
    }
    out<<"]}\n";
}
}

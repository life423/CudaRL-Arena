// Offline diagnostic compiled inside bank_swap. Nothing here runs in the app or trainer.
using World = chooser::World;
double gap_mm(const World& w) {
    return 1000.*tail::shoreline_clearance_m(larger_pond,w.motor.navigation.motion.body,w.pose);
}
V outward(const World& w) {
    const auto com=w.pose.com_m;
    const auto q=cudarl::pond_geometry_v1::sample(larger_pond,com.x,com.z);
    V n{float(-q.normal.x),0,float(-q.normal.z)};
    if(physics::norm(n)<1.e-6f){
        // The flat interior has no local uphill direction. Use the normal to the
        // shoreline at the same scaled azimuth, from the derivative of its outline.
        const double a=atan2(com.z/larger_pond.water_radius_z_m,com.x/larger_pond.water_radius_x_m);
        const double e=cudarl::pond_geometry_v1::edge(a),de=cudarl::pond_geometry_v1::edge_derivative(a);
        n={float(larger_pond.water_radius_z_m*(cos(a)*e+sin(a)*de)),0,
           float(larger_pond.water_radius_x_m*(sin(a)*e-cos(a)*de))};
    }
    return n/physics::norm(n);
}
double outward_angle(V v,V n) {
    return asin(std::clamp(double(physics::dot(horizontal(v),n)/physics::norm(horizontal(v))),-1.,1.))*180./tail::pi;
}
void offset_state(World& w,float mm,float degrees) {
    if(!mm&&!degrees)return;
    const auto center=w.pose.com_m,shift=outward(w)*(mm*.001f);
    const auto rot=physics::axis_rotation({0,1,0},degrees*tail::pi/180.f);
    auto point=[&](V p){return center+rot.rotate(p-center)+shift;};
    auto& m=w.motor.navigation.motion;auto& b=m.body;
    b.position=point(b.position*physics::scale)/physics::scale;
    if(degrees){
        b.orientation=rot*b.orientation;b.orientation.normalize();
        for(int i:{0,3}){
            const auto v=rot.rotate({b.velocity[i],b.velocity[i+1],b.velocity[i+2]});
            b.velocity[i]=v.x;b.velocity[i+1]=v.y;b.velocity[i+2]=v.z;
        }
    }
    for(auto& p:m.history)p=point(p);
    for(auto& p:w.motor.beat_feedback.positions)p=point(p);
    w.pose=w.motor.pose=tail::snapshot(b);
    if(gap_mm(w)<=0.)throw std::runtime_error("Perturbed state lacks positive clearance");
}
struct RunScore {
    double path=0,near_path=0,near_s=0,first_min=1e8,reward=0,gae=0,weight=1,trace_weight=1;
    int controls=0,slow=0,max_slow=0;
};
int greedy_action(Net& actor,const World& w,float (&obs)[chooser::inputs]) {
    chooser::observe(w,larger_pond,obs,6);actor.forward(obs,1);
    return int(std::max_element(actor.output(),actor.output()+chooser::actions)-actor.output());
}
void measure(RunScore& s,const World& w,int count,V previous,double prior_gap) {
    const auto& m=w.motor.navigation.motion;
    const auto hist=[&](int back){return back?m.history[(m.history_next+tail::turn_history_controls-back)%tail::turn_history_controls]:w.pose.com_m;};
    for(int back=count-1;back>=0;--back){
        const float speed=physics::norm(horizontal(hist(back)-hist(back+25)))/.5f;
        s.slow=speed<.006f?s.slow+1:0;s.max_slow=std::max(s.max_slow,s.slow);
    }
    const double d=1000.*physics::norm(horizontal(w.pose.com_m-previous));
    s.path+=d;s.controls+=count;
    if(prior_gap>0&&prior_gap<=20.&&gap_mm(w)>0&&gap_mm(w)<=20.&&physics::norm(velocity(w))>=.006f){
        s.near_path+=d;s.near_s+=count*.02;
    }
}
void run_fork(const World& original,const Weights& weights,const std::vector<float>& gait,const std::vector<float>& motor,
              int first,int mm,int deg,int mode,std::ostream& out){
    World w=original;offset_state(w,float(mm),float(deg));
    // Restart only the two write-only minimum accumulators for this measurement.
    // The native per-substep clearance test and all policy inputs stay intact.
    w.motor.min_gap_m=w.min_gap_m=FLT_MAX;
    Net actor(chooser::actor_spec()),critic({{chooser::inputs,32,1},{cudarl::nn::Activation::Tanh,cudarl::nn::Activation::Identity}});
    actor.params()=weights.actor;critic.params()=weights.critic;
    const int at=int(w.accepted_substeps/640);
    RunScore score;int first_used=-1;
    float obs[chooser::inputs];
    for(int t=0;at+t<150&&(!mode||t<30)&&!w.fault;++t){
        int a=greedy_action(actor,w,obs);
        if(t==0&&first>=0)a=first;
        if(mode&&t)a=mode==1?first:first/5*5+2;
        if(!t)first_used=a;
        critic.forward(obs,1);const float v=critic.output()[0];
        int visits=w.visits;double reward=0;
        if(!chooser::accept(w,a))throw std::runtime_error("Bad request");
        while(!chooser::ready(w)&&!w.fault){
            const auto before=w.pose.com_m;const double gap=gap_mm(w);
            const auto step=chooser::advance(w,gait.data(),motor.data(),larger_pond,4);
            reward+=step.reward;
            if(!w.fault)measure(score,w,step.controls,before,gap);
        }
        if(w.fault&&w.fault!=chooser::Clearance)throw std::runtime_error("Unexpected fault");
        if(!w.fault)reward+=tail::regional::reward_per_region*tail::regional::new_regions(w,visits);
        if(t<24){
            float next=0;if(!w.fault){chooser::observe(w,larger_pond,obs,6);critic.forward(obs,1);next=critic.output()[0];}
            score.gae+=score.trace_weight*(reward+gamma*next-v);score.reward+=score.weight*reward;
            score.trace_weight*=gamma*lambda;score.weight*=gamma;
        }
        if(t<30)score.first_min=std::min(score.first_min,double(w.min_gap_m)*1000.);
    }
    out<<at*.8<<','<<first_used<<','<<mm<<','<<deg<<','<<mode<<','<<w.accepted_substeps/800.<<','<<w.fault
       <<','<<1000.*w.min_gap_m<<','<<score.first_min<<','<<score.path<<','<<score.path/(score.controls*.02)
       <<','<<score.max_slow*.02<<','<<score.near_path<<','<<score.near_s<<','<<score.reward<<','<<score.gae<<'\n';
}
int perimeter(int argc,char** argv){
    if(argc!=7)throw std::runtime_error("Expected perimeter gait motor fork optimizer-dir output");
    auto gait=tail::read_navigation_weights(argv[2],tail::NavigationMode::Gait);
    auto motor=tail::steering::read_model(argv[3]);motor.weights.insert(motor.weights.end(),motor.frozen_skip.begin(),motor.frozen_skip.end());
    const auto bytes=cp::read(argv[4]);cp::Reader r{bytes};
    if(r.value<uint32_t>()!=1)throw std::runtime_error("Bad schema");auto w=r.value<World>();r.finish();
    if(w.accepted_substeps!=1920||!chooser::ready(w))throw std::runtime_error("Wrong fork");
    const auto weights=load_weights(argv[5],1,{});Net actor(chooser::actor_spec());actor.params()=weights.actor;
    const fs::path dir=argv[6];if(!fs::create_directory(dir))throw std::runtime_error("Output exists");
    const auto file=[&](const std::string& name){std::ofstream f(dir/name);f.exceptions(std::ios::badbit|std::ios::failbit);f<<std::setprecision(11);return f;};
    auto decisions=file("decisions.csv"),actions=file("preferences.csv"),coast=file("geometry.csv");
    decisions<<"time,action,x,z,head_x,head_z,body_deg,course_deg,body_outward_deg,course_outward_deg,rate_deg_s,speed_mm_s,clearance_mm,guard_min_mm\n";
    actions<<"time,action,p,held_mm,pulse_mm\n";coast<<"x,z,bed80_x,bed80_z\n";
    for(int i=0;i<=360;++i){
        auto rim=cudarl::pond_geometry_v1::outline(larger_pond,i*tail::pi/180.).point_m;
        double lo=0,hi=1;for(int j=0;j<32;++j){double f=(lo+hi)*.5;if(cudarl::pond_geometry_v1::sample(larger_pond,rim.x*f,rim.z*f).height_m<-.080)lo=f;else hi=f;}
        coast<<rim.x<<','<<rim.z<<','<<lo*rim.x<<','<<lo*rim.z<<'\n';
    }
    tail::dual_forecast::host_map(larger_pond);
    std::vector<World> forks;
    for(int tick=3;tick<150;++tick){
        float obs[chooser::inputs],lp[chooser::actions];int a=greedy_action(actor,w,obs);
        if(tick==3&&a!=14)throw std::runtime_error("Wrong starting trajectory");
        const auto vel=velocity(w),n=outward(w),head=w.motor.navigation.motion.body.orientation.rotate({1,0,0});
        const auto& m=w.motor.navigation.motion;
        const auto ago=[&](int controls){return m.history[(m.history_next+tail::turn_history_controls-controls)%tail::turn_history_controls];};
        const auto past=horizontal(ago(25)-ago(50))/.5f;
        const double rate=tail::yaw_offset_error(past,vel)*180./tail::pi/.5;
        decisions<<tick*.8<<','<<a<<','<<w.pose.com_m.x<<','<<w.pose.com_m.z<<','<<head.x<<','<<head.z<<','<<angle(head)<<','<<angle(vel)<<','
                 <<outward_angle(head,n)<<','<<outward_angle(vel,n)<<','<<rate<<','<<1000.*physics::norm(vel)<<','<<gap_mm(w)<<','<<1000.*w.min_gap_m<<'\n';
        if(tick==64||tick==83||tick==90||tick==99||tick==101||tick==110){
            forks.push_back(w);cudarl::rl::log_softmax(actor.output(),chooser::actions,lp);
            for(int j=0;j<chooser::actions;++j)actions<<tick*.8<<','<<j<<','<<exp(lp[j])<<','<<80.*obs[35+j]<<','<<80.*obs[50+j]<<'\n';
        }
        if(!chooser::accept(w,a))throw std::runtime_error("Reference request failed");
        while(!chooser::ready(w)&&!w.fault)chooser::advance(w,gait.data(),motor.weights.data(),larger_pond,4);
        if(w.fault)throw std::runtime_error("Reference failed to reproduce");
    }
    if(w.accepted_substeps!=96000||forks.size()!=6)throw std::runtime_error("Incomplete replay");
    std::vector<std::future<void>> jobs;
    for(auto& state:forks)jobs.push_back(std::async(std::launch::async,[&,state]{
        auto out=file("fork-"+std::to_string(state.accepted_substeps/640)+".csv");
        out<<"time,first,offset_mm,yaw_deg,mode,end_s,fault,min_bound_mm,min_to_24_mm,path_mm,mean_speed,max_stall_s,near_path_mm,near_s,R19,A19\n";
        float obs[chooser::inputs];Net net(chooser::actor_spec());net.params()=weights.actor;const int a=greedy_action(net,state,obs);
        for(int j=0;j<chooser::actions;++j)run_fork(state,weights,gait,motor.weights,j,0,0,0,out);
        for(int mm:{-1,0,1})for(int deg:{-1,0,1})if(mm||deg)run_fork(state,weights,gait,motor.weights,-1,mm,deg,0,out);
        for(int mode:{1,2})run_fork(state,weights,gait,motor.weights,a,0,0,mode,out);
        const int tick=int(state.accepted_substeps/640);
        if(tick==64||tick==90){
            auto draws=file("credit-"+std::to_string(tick)+".csv");
            draws<<"policy,first,rep,t,action,p,V,Vnext,V0,V0next,transport,visit,regional,stall,stop,tangent,reward,fault,substeps,x,y,z,facing,heading,course,rolling_mm_s,turn_deg,path_mm,min_motor_gap_mm,shore_gap_mm\n";
            Weights frozen=weights;frozen.collection_critic=frozen.critic;
            for(int rep=0;rep<16;++rep)for(int request:{a,tick==64?14:9})
                score_branch(state,frozen,1,request,rep,gait,motor.weights,draws);
        }
    }));
    for(auto& j:jobs)j.get();return 0;
}

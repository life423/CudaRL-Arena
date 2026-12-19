// This source is appended only to the private Release diagnostic.
namespace bank_swap {
using Vec = std::vector<float>;
void advance_request(World& w, int action, const Vec& gait, const Vec& motor) {
    if (!chooser::accept(w,action)) throw std::runtime_error("Request rejected");
    while (!chooser::ready(w) && !w.fault) chooser::advance(w,gait.data(),motor.data(),larger_pond,4);
    if (w.fault) throw std::runtime_error("Unexpected protective stop");
}
// A negative sampled point witnesses overlap of the protective envelope and bed.
// Positive samples alone cannot certify separation.
double sampled_envelope_gap(const World& w) {
    double best=1e9;
    for(int k=-1;k<=tail::stations;++k) {
        const auto c=k<0?w.motor.navigation.motion.body.position*physics::scale:w.pose.spine_m[k];
        const double r=k<0?.011:.012;
        for(int j=0;j<=8;++j)for(int h=0;h<32;++h) {
            const double t=j*tail::pi/16.,a=h*tail::pi/16.;
            const auto bed=cudarl::pond_geometry_v1::sample(larger_pond,c.x+r*sin(t)*cos(a),c.z+r*sin(t)*sin(a));
            best=std::min(best,c.y-r*cos(t)-bed.height_m);
        }
    }
    return 1000*best;
}
World place(const World& shape, V com, float yaw) {
    World b=shape;
    const auto q=physics::axis_rotation({0,1,0},yaw);
    auto move=[&](V v){return com+q.rotate(v-shape.pose.com_m);};
    auto& pos=b.motor.navigation.motion.body.position;
    pos=move(pos*physics::scale)/physics::scale;
    for(auto& p:b.pose.spine_m)p=move(p);
    b.pose.com_m=com;
    return b;
}
void trace_prediction(World w,int action,int pulse,const Vec& gait,const Vec& motor,std::ostream& out) {
    const auto original=w;
    const int start=int(w.accepted_substeps/640);
    auto& tap=tail::dual_forecast::tap;
    tap={};tap.active=true;tap.action=action;tap.pulse=pulse;
    const auto f=tail::dual_forecast::forecast(w.motor,larger_pond,true);
    tap.active=false;
    if (!f.valid || tap.selected<0)throw std::runtime_error("No forecast minimum");
    auto initial=tail::fast::feedback_sample(w.motor).velocity_m_s;
    initial.y=0;
    const auto bound=1000.*(pulse?f.pulse[action]:f.held[action]);
    out<<start*.8<<",0,"<<action<<','<<gap_mm(w)<<','<<gap_mm(w)<<','<<gap_mm(w)<<','<<gap_mm(w)<<','<<gap_mm(w)
       <<','<<gap_mm(w)<<','<<sampled_envelope_gap(w)<<",0,0,0,"<<physics::norm(initial)*1000<<','<<physics::norm(initial)*1000
       <<','<<w.pose.com_m.x<<','<<w.pose.com_m.z<<','<<w.pose.com_m.x<<','<<w.pose.com_m.z<<",0,"<<bound<<"\n";
    for(int t=0;t<30;++t){
        const auto& pred=tap.point[t];
        const int applied=pulse&&t?action/5*5+2:action;
        w.motor.min_gap_m=w.min_gap_m=FLT_MAX;
        advance_request(w,applied,gait,motor);
        auto v=tail::fast::feedback_sample(w.motor).velocity_m_s;v.y=0;
        const auto imagined=place(original,pred.com,pred.theta);
        const auto observed_shape=place(w,pred.com,0);
        const auto observed_center=place(original,w.pose.com_m,pred.theta);
        if(std::abs(gap_mm(imagined)-1000.*pred.qualified)>.002)throw std::runtime_error("Projected pose mismatch");
        out<<start*.8<<','<<(t+1)*.8<<','<<applied<<','<<pred.qualified*1000.<<','<<gap_mm(w)<<','<<1000.*w.min_gap_m
           <<','<<gap_mm(observed_shape)<<','<<gap_mm(observed_center)<<','<<pred.map*1000.<<','<<sampled_envelope_gap(imagined)
           <<','<<1000.*physics::norm(horizontal(w.pose.com_m-pred.com))<<','<<pred.theta*180./tail::pi<<','<<tail::yaw_offset_error(initial,v)*180./tail::pi
           <<','<<pred.speed*1000.<<','<<physics::norm(v)*1000.<<','<<pred.com.x<<','<<pred.com.z<<','<<w.pose.com_m.x<<','<<w.pose.com_m.z
           <<','<<(t==tap.selected)<<','<<bound<<'\n';
    }
}
void trace_speed(World w,int first,const Weights& weights,const Vec& gait,const Vec& motor,std::ostream& out) {
    Net net(chooser::actor_spec());net.params()=weights.actor;
    const int start=int(w.accepted_substeps/640);
    for(int t=start;t<150;++t){
        float obs[chooser::inputs];int a=greedy_action(net,w,obs);
        if(t==start) a=first;
        if(!chooser::accept(w,a))throw std::runtime_error("Request rejected");
        while(!chooser::ready(w)&&!w.fault){
            chooser::advance(w,gait.data(),motor.data(),larger_pond,4);
            out<<start*.8<<','<<first<<','<<w.accepted_substeps/800.<<','<<a<<','<<physics::norm(velocity(w))*1000.
               <<','<<physics::norm(tail::fast::feedback_sample(w.motor).velocity_m_s)*1000.
               <<','<<gap_mm(w)<<','<<w.pose.com_m.x<<','<<w.pose.com_m.z<<','<<w.stall_s<<','<<w.fault<<'\n';
        }
        if(w.fault)throw std::runtime_error("Speed branch stopped");
    }
}
int investigate(int argc,char** argv){
    if(argc!=6)throw std::runtime_error("Expected gait motor snapshot checkpoint-dir new-output");
    auto gait=tail::read_navigation_weights(argv[1],tail::NavigationMode::Gait);
    auto motor=tail::steering::read_model(argv[2]);motor.weights.insert(motor.weights.end(),motor.frozen_skip.begin(),motor.frozen_skip.end());
    auto bytes=cp::read(argv[3]);cp::Reader r{bytes};
    if(r.value<uint32_t>()!=1)throw std::runtime_error("Bad snapshot");
    auto w=r.value<World>();r.finish();
    if(w.accepted_substeps!=1920||!chooser::ready(w))throw std::runtime_error("Wrong 2.4 s start");
    auto weights=load_weights(argv[4],1,{});Net net(chooser::actor_spec());net.params()=weights.actor;
    fs::path dir=argv[5];if(!fs::create_directory(dir))throw std::runtime_error("Output exists");
    std::ofstream forecast(dir/"forecast.csv"),speed(dir/"speed.csv");
    for(auto* f:{&forecast,&speed}){f->exceptions(std::ios::badbit|std::ios::failbit);*f<<std::setprecision(11);}
    forecast<<"start,horizon,action,predicted_mm,observed_mm,interval_bound_mm,pred_com_actual_shape_mm,actual_com_pred_shape_mm,map_mm,pred_sphere_witness_mm,com_error_mm,pred_course_change_deg,actual_course_change_deg,pred_mid_speed,actual_end_speed,px,pz,ax,az,selected,reported_raw_mm\n";
    speed<<"start,first,time,action,rolling_speed,feedback_speed,qualified_mm,x,z,stall_counter,fault\n";
    for(int i=3;i<150;++i){
        float obs[chooser::inputs];int a=greedy_action(net,w,obs);
        if(i==99||i==101){
            if (a!=(i==99?10:13))throw std::runtime_error("Reference forecast state mismatch");
            trace_prediction(w,a,i==99,gait,motor.weights,forecast);
        }
        if(i==90) for(int alt:{5,9,10,14}) trace_speed(w,alt,weights,gait,motor.weights,speed);
        if(i==101||i==102)for(int alt:{10,12,13,14}) trace_speed(w,alt,weights,gait,motor.weights,speed);
        advance_request(w,a,gait,motor.weights);
    }
    std::cout<<"Reference finished "<<w.accepted_substeps<<" substeps, fault "<<w.fault<<'\n';return 0;
}
}
int main(int argc,char** argv){try{return bank_swap::investigate(argc,argv);}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}

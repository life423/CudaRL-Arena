namespace fresh {
struct Pose {physics::BodyState body; tail::Snapshot shape; float guard;};
std::vector<Pose> samples;
void capture(const physics::BodyState& b,const tail::Snapshot& p,float guard){samples.push_back({b,p,guard});}
struct Part {double lower;tail::ProofTrace proof;};
Part section(V a,V b,double radius){
    const auto& p=larger_pond;
    const double axis=std::min(p.water_radius_x_m,p.water_radius_z_m);
    const double flat=std::min(p.flat_radius_x_m/p.water_radius_x_m,p.flat_radius_z_m/p.water_radius_z_m);
    Part s{tail::capsule_wet_gap(p,a,b,radius,axis,flat),{}};
    if(s.lower<=0)s.lower=std::max(s.lower,tail::footprint_wet_gap(p,a,b,radius));
    if(s.lower<=0)s.lower=tail::certify_capsule(p,a,b,radius,s.lower,&s.proof);
    return s;
}
struct Witness { double gap=1e3,x=0,z=0;int link=-2; };
Witness surface(V a,V b,double radius,int link){
    // A sampled physical point on the lower protective sphere or capsule.
    // Refine the smallest sampled value. This is an upper bound on the exact minimum.
    Witness best;double t0=0,p0=0,h0=0;
    auto test=[&](double t,double p,double h){
        t=std::clamp(t,0.,1.);p=std::clamp(p,0.,.5*double(tail::pi));
        double x=a.x+t*(b.x-a.x)+radius*sin(p)*cos(h),z=a.z+t*(b.z-a.z)+radius*sin(p)*sin(h);
        double y=a.y+t*(b.y-a.y)-radius*cos(p);
        double gap=y-cudarl::pond_geometry_v1::sample(larger_pond,x,z).height_m;
        if(gap<best.gap){best={gap,x,z,link};t0=t;p0=p;h0=h;}
    };
    for(int t=0;t<=(link<0?0:4);++t)for(int p=0;p<=4;++p)for(int h=0;h<(p?16:1);++h)
        test(t*.25,p*tail::pi/8.,h*tail::pi/8.);
    for(int i=0;i<14;++i){
        const double dt=std::ldexp(.25,-i),da=std::ldexp(double(tail::pi)/8.,-i);
        const double t=t0,p=p0,h=h0;
        for(int k=-1;k<=1;++k)for(int j=-1;j<=1;++j)for(int l=-1;l<=1;++l)test(t+k*dt,p+j*da,h+l*da);
    }
    return best;
}
Pose transform(const Pose& p,V com,float theta){
    auto out=p;auto q=physics::axis_rotation({0,1,0},theta);
    auto place=[&](V x){return com+q.rotate(x-p.shape.com_m);};
    out.body.position=place(p.body.position*physics::scale)/physics::scale;
    for(auto& x:out.shape.spine_m)x=place(x);
    out.shape.com_m=com;
    return out;
}
void emit(std::ostream& out,const char* source,int step,const Pose& pose,bool detail,int selected=0){
    const auto h=pose.body.position*physics::scale;
    const auto head=section(h,h,.011);
    auto tailpart=head;tailpart.lower=1e3;int limiting=-1;
    Witness tailhit;
    for(int i=0;i<tail::stations;++i){
        auto a=pose.shape.spine_m[i],b=pose.shape.spine_m[i+1];
        auto s=section(a,b,.012);
        if(s.lower<tailpart.lower){tailpart=s;limiting=i;}
        if(detail){auto hit=surface(a,b,.012,i);if(hit.gap<tailhit.gap)tailhit=hit;}
    }
    const double broad=tail::submerged_gap_m(larger_pond,pose.body,pose.shape);
    const double whole=tail::shoreline_clearance_m(larger_pond,pose.body,pose.shape);
    const double local=std::min(head.lower,tailpart.lower);
    if(std::abs(whole-(broad>.030?broad:std::max(broad,local)))>1e-9)throw std::runtime_error("Sections do not reconcile");
    out<<source<<','<<step<<','<<step/800.<<','<<selected<<','<<whole*1000<<','<<head.lower*1000<<','<<tailpart.lower*1000<<','<<limiting
       <<','<<int(head.proof.reason)<<','<<int(tailpart.proof.reason)<<','<<broad*1000<<','<<pose.shape.com_m.x<<','<<pose.shape.com_m.z
       <<','<<h.x<<','<<h.z<<','<<pose.shape.spine_m[tail::stations].x<<','<<pose.shape.spine_m[tail::stations].z;
    if(detail){
        auto hit=surface(h,h,.011,-1);
        out<<','<<1000*hit.gap<<','<<1000*tailhit.gap<<','<<tailhit.link<<','<<hit.x<<','<<hit.z<<','<<tailhit.x<<','<<tailhit.z;
    }else out<<",,,,,,,";
    if(std::string(source)=="actual")out<<','<<1000.*pose.guard;else out<<',';
    out<<'\n';
}
void inspect(Models& m,World w,const fs::path& dir){
    Net actor(chooser::actor_spec());actor.params()=m.policy;
    while(w.accepted_substeps<640&&!w.fault){
        if(chooser::ready(w)){float obs[chooser::inputs];chooser::accept(w,greedy_action(actor,w,obs));}
        chooser::advance(w,m.gait.data(),m.packed_motor.data(),larger_pond,4);
    }
    if(w.accepted_substeps!=640||!chooser::ready(w))throw std::runtime_error("Wrong fork");
    const Pose initial{w.motor.navigation.motion.body,w.pose,float(tail::motion_wet_gap_m(larger_pond,w.motor.navigation.motion.body,w.pose))};
    const int action=4;
    std::array<df::Trial,2> prediction;
    std::array<float,2> bound;
    for(int i=0;i<2;++i){
        df::trial={};df::trial.active=true;df::trial.model=i;df::trial.action=action;
        const auto f=df::forecast(w.motor,larger_pond,true);prediction[i]=df::trial;df::trial.active=false;
        if(!f.valid)throw std::runtime_error("Unavailable forecast");
        bound[i]=1000.f*f.held[action];
    }
    if(std::abs(bound[0]+17.911689356)>.001||std::abs(bound[1]-.00948177330429)>.001)
        throw std::runtime_error("Archived warning mismatch");
    tail::inspect_pose=capture;
    auto native=replay(w,action,false,m.gait,m.packed_motor);
    tail::inspect_pose=nullptr;
    if(native.fault!=2||native.steps!=6114||samples.size()!=6115||std::abs(native.guard+10.8277611434)>.0001)
        throw std::runtime_error("Archived native stop mismatch");
    auto out=output(dir/"geometry.csv","source,step,horizon_s,nominated,whole_mm,head_mm,tail_mm,limiting_link,head_proof,tail_proof,broad_mm,com_x,com_z,head_x,head_z,tip_x,tip_z,head_surface_mm,tail_surface_mm,surface_link,head_witness_x,head_witness_z,tail_witness_x,tail_witness_z,guard_mm");
    emit(out,"actual",0,initial,true);
    for(int s=1;s<=int(samples.size());++s)emit(out,"actual",s,samples[s-1],s%16==0||s==int(samples.size()));
    for(int i=0;i<2;++i){
        const char* name=i?"body":"current";emit(out,name,0,initial,true);
        for(int j=0;j<30;++j){
            const auto& pt=prediction[i].points[j];const int s=(j+1)*640;
            auto projected=transform(initial,pt.com,pt.body);
            emit(out,name,s,projected,true,j==prediction[i].nominated);
            if(s<=int(samples.size())){
                const auto& actual=samples[s-1];
                if(i==0)emit(out,"actual_shape_pred_com",s,transform(actual,pt.com,0),true);
                emit(out,i?"body_shape_actual_com":"current_shape_actual_com",s,transform(initial,actual.shape.com_m,pt.body),true);
            }
        }
        std::cout<<name<<" nominated horizon "<<(prediction[i].nominated+1)*.8<<" s bound "<<bound[i]<<" mm\n";
    }
    std::cout<<"Rejected attempt "<<samples.size()<<" guard "<<native.guard<<" mm\n";
}
}
int main(int argc,char** argv){try{return fresh::study(argc,argv);}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}

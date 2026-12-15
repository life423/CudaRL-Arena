namespace fresh {
using Offsets=std::array<V,tail::stations+2>;
struct Measured {physics::BodyState body; tail::Snapshot pose; float guard;};
std::vector<Measured> frames;
void capture(const physics::BodyState& b,const tail::Snapshot& p,float g){frames.push_back({b,p,g});}
struct Geometry {V com; float yaw; Offsets offsets;};
Geometry original(const World& w){
    Geometry g{w.pose.com_m,0};
    const auto shape=tail::maneuver_room::envelope(w.motor,larger_pond);
    std::copy_n(shape.offset,g.offsets.size(),g.offsets.begin());return g;
}
Geometry swap_one(Geometry g,const Measured& m,const physics::Q& initial,int mode){
    if(mode==1)g.com=m.pose.com_m;
    if(mode==2){
        for(auto& d:g.offsets)d=m.body.orientation.rotate(initial.inverse(d));
        g.yaw=0;
    }
    if(mode==3){
        for(size_t k=0;k<g.offsets.size();++k){
            const auto point=k?m.pose.spine_m[k-1]:m.body.position*physics::scale;
            g.offsets[k]=initial.rotate(m.body.orientation.inverse(point-m.pose.com_m));
        }
    }
    return g;
}
float certified(const World& w,const Geometry& g){
    auto b=w.motor.navigation.motion.body;auto p=w.pose;p.com_m=g.com;
    const auto rotation=physics::axis_rotation({0,1,0},g.yaw);
    b.position=(g.com+rotation.rotate(g.offsets[0]))/physics::scale;
    for(int i=0;i<=tail::stations;++i)p.spine_m[i]=g.com+rotation.rotate(g.offsets[i+1]);
    return float(tail::shoreline_clearance_m(larger_pond,b,p));
}
// Match the production map nomination, including its water surface bound.
float estimate(const Geometry& g){
    const auto& p=larger_pond;const auto table=df::host_map(p).data();
    const float sx=float((df::grid-1)/2./(p.water_radius_x_m*1.06)),sz=float((df::grid-1)/2./(p.water_radius_z_m*1.06));
    const float c=cosf(g.yaw),s=sinf(g.yaw);float cap=FLT_MAX;
    for(size_t k=0;k<g.offsets.size();++k){
        const auto d=g.offsets[k];const float x=g.com.x+c*d.x+s*d.z,z=g.com.z+c*d.z-s*d.x;
        cap=fminf(cap,-(g.com.y+d.y+(k?.012f:.011f)));
        cap=fminf(cap,g.com.y+d.y-df::bed(table,(df::grid-1)*.5f+x*sx,(df::grid-1)*.5f+z*sz,k==0));
    }
    return cap-1e-6f;
}
Geometry project(const Geometry& start,const df::Trial& tr,int n){
    const int i=(n-1)/640,left=i*640;const auto& end=tr.points[i];
    auto g=start;g.com=end.com;g.yaw=end.body;
    if(n!=left+640){
        const float u=(n-left)/640.f;
        auto from=i?tr.points[i-1].com:start.com;float theta=i?tr.points[i-1].body:0;
        g.com=from+(end.com-from)*u;g.yaw=theta+u*remainderf(end.body-theta,2*tail::pi);
    }
    return g;
}
void inspect(Models& m,World w,const fs::path& dir){
    const int tick=std::stoi(std::getenv("FORK_TICK")),group=std::stoi(std::getenv("SPEED_GROUP"));
    Net actor(chooser::actor_spec());actor.params()=m.policy;
    while(!w.fault && w.accepted_substeps<tick*640){
        if(chooser::ready(w)){float obs[chooser::inputs];if(!chooser::accept(w,greedy_action(actor,w,obs)))throw std::runtime_error("Prefix rejected");}
        chooser::advance(w,m.gait.data(),m.packed_motor.data(),larger_pond,4);
    }
    if(w.fault||!chooser::ready(w)||w.accepted_substeps!=tick*640)throw std::runtime_error("Invalid fork");
    const auto start=original(w);const auto initial=w.motor.navigation.motion.body.orientation;
    const float current=float(tail::shoreline_clearance_m(larger_pond,w.motor.navigation.motion.body,w.pose));
    for(int a=5*group;a<5*(group+1);++a)for(int p=0;p<(a%5==2?1:2);++p){
        const auto key=std::to_string(a)+"-"+std::to_string(p);const auto file=dir/(key+".csv");
        if(fs::exists(file))continue;
        df::trial={};df::trial.active=true;df::trial.action=a;df::trial.pulse=p;
        const auto f=df::forecast(w.motor,larger_pond,true);const auto track=df::trial;df::trial.active=false;
        if(!f.valid)throw std::runtime_error("Invalid predictor");
        const float baseline=p?f.pulse[a]:f.held[a];
        frames.clear();tail::inspect_pose=capture;
        const auto r=replay(w,a,p,m.gait,m.packed_motor);tail::inspect_pose=nullptr;
        if(int(frames.size())!=r.steps+int(r.fault==2)|| (r.fault!=0 &&r.fault!=2))throw std::runtime_error("Invalid replay");
        const int last=int(frames.size());
        // For safe controls use their minimum native motion-guard frame, ties earliest.
        const int critical=r.fault?last:1+int(std::min_element(frames.begin(),frames.end(),[](const auto& x,const auto& y){return x.guard<y.guard;})-frames.begin());
        float window[4]{},at_frame[4]{};
        for(int mode=0;mode<4;++mode){
            auto best=start;float low=estimate(start);
            for(int n=640;n<=19200;n+=640){
                auto g=project(start,track,n);
                if(n<=last)g=swap_one(g,frames[n-1],initial,mode);
                const float score=estimate(g);if(score<low){low=score;best=g;}
            }
            window[mode]=fminf(current,certified(w,best))*1000;
            at_frame[mode]=1000*certified(w,swap_one(project(start,track,critical),frames[critical-1],initial,mode));
        }
        if(std::abs(window[0]-1000*baseline)>.0001f || (window[0]<=0)!=(baseline<=0))throw std::runtime_error("Production nomination drift");
        const auto& mid=frames[critical-1];
        const bool missed=baseline>0&&r.fault==2;
        if(missed){
            auto trace=output(dir/(key+"-trace.csv"),"substep,t_s,measured_mm,baseline_mm,path_mm,orientation_mm,tail_mm");
            // Include first numerical discrepancy, decision-grid frames and the first rejected pose.
            bool found=false;
            for(int n=1;n<=last;++n){
                if(found && n%640 && n!=last)continue;
                const auto& sample=frames[n-1];const auto base=project(start,track,n);
                const double actual=1000*tail::shoreline_clearance_m(larger_pond,sample.body,sample.pose);
                const float pred=1000*certified(w,base);
                if(!found && std::abs(actual-pred)>.001)found=true;
                else if(n!=1&&n%640&&n!=last)continue;
                trace<<n<<','<<n/800.<<','<<actual<<','<<pred;
                for(int mode=1;mode<4;++mode)trace<<','<<1000*certified(w,swap_one(base,sample,initial,mode));
                trace<<'\n';
            }
        }
        auto temp=dir/(key+".partial");
        auto row=output(temp,"tick,action,pulse,fault,steps,near_s,baseline_mm,path_mm,orientation_mm,tail_mm,critical_step,guard_mm,actual_mm,frame_base_mm,frame_path_mm,frame_orientation_mm,frame_tail_mm");
        row<<tick<<','<<a<<','<<p<<','<<r.fault<<','<<r.steps<<','<<r.longest;
        for(float value:window)row<<','<<value;
        row<<','<<critical<<','<<1000.*mid.guard<<','<<1000.*tail::shoreline_clearance_m(larger_pond,mid.body,mid.pose);
        for(float value:at_frame)row<<','<<value;
        row<<'\n';row.close();fs::rename(temp,file);
    }
}
}
int main(int argc,char** argv){try{return fresh::study(argc,argv);}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}

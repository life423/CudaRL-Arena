namespace fresh {
constexpr int points=tail::stations+2;
using Shape=std::array<V,points>;
struct BeatFrame {float yaw,rate,bearing; Shape offset;};
struct Beat {float period;std::vector<BeatFrame> frames;};
V rotate(V p,float yaw){return physics::axis_rotation({0,1,0},yaw).rotate(p);}
float bearing(const World& w){const auto f=w.motor.navigation.motion.body.orientation.rotate({1,0,0});return atan2f(-f.z,f.x);}
Shape shape(const World& w){
    Shape out;out[0]=w.motor.navigation.motion.body.position*physics::scale-w.pose.com_m;
    for(int i=1;i<points;++i)out[i]=w.pose.spine_m[i-1]-w.pose.com_m;
    return out;
}
void calibrate(World w,const Models& m,const fs::path& file){
    // Observe the original four-control motor cadence at its native substeps.
    static std::vector<BeatFrame> measured;
    measured.clear();
    tail::inspect_pose=[](const physics::BodyState& b,const tail::Snapshot& p,float){
        Shape offsets;
        offsets[0]=b.position*physics::scale-p.com_m;
        for(int i=1;i<points;++i)offsets[i]=p.spine_m[i-1]-p.com_m;
        const auto f=b.orientation.rotate({1,0,0});
        measured.push_back({b.angle[0],b.velocity[6],atan2f(-f.z,f.x),offsets});
    };
    const auto actual=replay(w,4,false,m.gait,m.packed_motor);
    tail::inspect_pose=nullptr;
    if(actual.steps!=6114||actual.fault!=2)throw std::runtime_error("Calibration trace mismatch");
    float previous=w.motor.navigation.motion.body.velocity[6];
    int crossings=0;
    std::vector<BeatFrame> frames;
    for(const auto& frame:measured){
        if(previous<=0&&frame.rate>0)++crossings;
        previous=frame.rate;
        if(crossings)frames.push_back(frame);
        if(crossings==2)break;
    }
    if(crossings!=2||frames.size()<20)throw std::runtime_error("Missing beat");
    const float base=frames.front().bearing,change=remainderf(frames.back().bearing-base,2*tail::pi);
    std::ofstream f(file);f.exceptions(std::ios::badbit|std::ios::failbit);
    f<<std::setprecision(10)<<frames.size()-1<<' '<<(frames.size()-1)/800.f<<'\n';
    for(size_t i=0;i+1<frames.size();++i){
        const auto& b=frames[i];float smooth=base+change*float(i)/(frames.size()-1);
        f<<b.yaw<<' '<<b.rate<<' '<<remainderf(b.bearing-smooth,2*tail::pi);
        for(auto d:b.offset){d=rotate(d,-smooth);f<<' '<<d.x<<' '<<d.y<<' '<<d.z;}
        f<<'\n';
    }
}
Beat read_beat(const fs::path& p){
    std::ifstream f(p);f.exceptions(std::ios::failbit|std::ios::badbit);
    int n;Beat beat;f>>n>>beat.period;if(n<20||n>2000)throw std::runtime_error("Bad beat");
    beat.frames.resize(n);
    for(auto& b:beat.frames){f>>b.yaw>>b.rate>>b.bearing;for(auto& d:b.offset)f>>d.x>>d.y>>d.z;}
    return beat;
}
struct Phase {size_t index;float period,orientation;};
Phase match(const World& w,const Beat& beat){
    const auto& b=w.motor.navigation.motion.body;
    float amp=0,rate=0;
    for(const auto& f:beat.frames){amp=std::max(amp,std::abs(f.yaw));rate=std::max(rate,std::abs(f.rate));}
    if(amp<=0||rate<=0)throw std::runtime_error("Flat calibration");
    size_t index=0;float best=FLT_MAX;
    for(size_t i=0;i<beat.frames.size();++i){
        const auto& f=beat.frames[i];const float u=(f.yaw-b.angle[0])/amp,v=(f.rate-b.velocity[6])/rate;
        if(u*u+v*v<best){best=u*u+v*v;index=i;}
    }
    const auto sample=tail::fast::whole_beat_sample(w.motor);
    float period=sample.period_measured?sample.period_s:beat.period;
    return {index,period,bearing(w)-beat.frames[index].bearing};
}
Shape prediction_shape(const Shape& initial,const Beat& beat,const Phase& phase,float t){
    const int n=int(beat.frames.size());
    const double pos=std::fmod(phase.index+double(t)/phase.period*n,n);
    const int k=int(pos);const float f=float(pos-k);
    Shape out;
    for(int j=0;j<points;++j){
        const auto delta=beat.frames[k].offset[j]*(1-f)+beat.frames[(k+1)%n].offset[j]*f-beat.frames[phase.index].offset[j];
        out[j]=initial[j]+rotate(delta,phase.orientation);
    }
    return out;
}
float gap(const World& w,const Shape& s,V com,float yaw){
    auto b=w.motor.navigation.motion.body;auto p=w.pose;p.com_m=com;
    auto q=physics::axis_rotation({0,1,0},yaw);
    b.position=(com+q.rotate(s[0]))/physics::scale;
    for(int j=1;j<points;++j)p.spine_m[j-1]=com+q.rotate(s[j]);
    return float(tail::shoreline_clearance_m(larger_pond,b,p));
}
void study_sweep(Models& m,World w,const fs::path& dir,uint32_t seed){
    const bool calibration=seed==0x20261201u;
    const auto template_path=dir.parent_path()/"calibration"/"beat.txt";
    Beat beat;if(!calibration)beat=read_beat(template_path);
    Net actor(chooser::actor_spec());actor.params()=m.policy;
    auto rows=output(dir/"windows.csv","tick,action,pulse,valid,fault,steps,near_seconds,current_mm,body_mm,dense_mm,sweep_mm,period_s");
    std::ifstream archived(dir.parent_path().parent_path()/dir.filename()/"windows.csv");
    std::string line;
    if(!calibration && !std::getline(archived,line))throw std::runtime_error("Missing archived outcomes");
    for(int tick=0;tick<=3&&!w.fault;++tick){
        float obs[chooser::inputs];const int choice=greedy_action(actor,w,obs);
        if(tick==1||tick==3){
            if(w.accepted_substeps!=tick*640||!chooser::ready(w))throw std::runtime_error("Wrong decision");
            if(calibration){calibrate(w,m,template_path);return;}
            const auto init=shape(w);auto phase=match(w,beat);
            std::vector<Shape> moving(481);
            for(int i=0;i<=480;++i)moving[i]=prediction_shape(init,beat,phase,.05f*i);
            for(int a=0;a<15;++a)for(int pulse=0;pulse<(a%5==2?1:2);++pulse){
                float bounds[2]{},dense=gap_mm(w)*.001f,sweep=dense;
                bool valid=true;
                for(int model=0;model<2;++model){
                    df::trial={};df::trial.active=true;df::trial.action=a;df::trial.model=model;df::trial.pulse=pulse;
                    const auto response=df::forecast(w.motor,larger_pond,true);df::trial.active=false;
                    if(!response.valid){valid=false;break;}
                    bounds[model]=pulse?response.pulse[a]:response.held[a];
                    if(model==0)continue;
                    V from=w.pose.com_m;float yaw=0;
                    for(int j=0;j<30;++j){
                        const auto& to=df::trial.points[j];
                        for(int k=1;k<=16;++k){
                            float u=k/16.f;auto com=from+(to.com-from)*u;
                            float theta=yaw+u*remainderf(to.body-yaw,2*tail::pi);
                            dense=std::min(dense,gap(w,init,com,theta));
                            sweep=std::min(sweep,gap(w,moving[16*j+k],com,theta));
                        }
                        from=to.com;yaw=to.body;
                    }
                }
                if(!std::getline(archived,line))throw std::runtime_error("Missing paired window");
                std::istringstream input(line);std::vector<std::string> fields;std::string field;
                while(std::getline(input,field,','))fields.push_back(field);
                if(fields.size()!=12||std::stoi(fields[0])!=tick||std::stoi(fields[1])!=a||
                   std::stoi(fields[2])!=pulse||std::stoi(fields[3])!=int(valid))throw std::runtime_error("Window mismatch");
                if(valid && (std::abs(std::stod(fields[7])-bounds[0]*1000)>.0001||
                             std::abs(std::stod(fields[8])-bounds[1]*1000)>.0001))throw std::runtime_error("Baseline drift");
                rows<<tick<<','<<a<<','<<pulse<<','<<valid<<','<<fields[4]<<','<<fields[5]<<','<<fields[6];
                for(auto x:{bounds[0],bounds[1],dense,sweep}){rows<<',';if(valid)rows<<x*1000;}
                rows<<','<<phase.period<<'\n';
            }
        }
        if(tick==3)break;
        if(chooser::ready(w) && !chooser::accept(w,choice))throw std::runtime_error("Prefix request");
        while(!chooser::ready(w)&&!w.fault)chooser::advance(w,m.gait.data(),m.packed_motor.data(),larger_pond,4);
    }
    std::cout<<"prefix_substeps="<<w.accepted_substeps<<" fault="<<w.fault<<'\n';
}
}
int main(int argc,char** argv){try{return fresh::study(argc,argv);}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}

// Standalone offline intervention test. The deployed controllers and headers are unchanged.
#define main original_evaluation_main
#include "rate-evaluate.cpp"
#undef main
namespace {
using World=chooser::World;
using Actor=cudarl::split::CpuActor;
constexpr double degrees=180./tail::pi;
void require(bool condition,const char* why){if(!condition)throw std::runtime_error(why);}
double speed(const World& w){return physics::norm(w.pose.com_velocity_m_s)*1000.;}
int pick(Actor& actor,const float* obs){
    actor.forward(obs,1);const auto p=actor.output();
    return int(std::max_element(p,p+chooser::actions)-p);
}
float amp(float x){return expf(logf(2.f)*tanhf(x));}

double phase(const World& w){
    const auto& b=w.motor.navigation.motion.body;
    return degrees*atan2(b.velocity[6]/tail::gait_nominal_rate,b.angle[0]);
}
void set_request(World& w,V direction){
    auto& nav=w.motor.navigation;
    nav.legs[nav.active_leg].heading=direction;
    nav.motion.request.heading=direction;
    nav.motion.request.terminal_velocity_m_s=direction*w.config.target_speed_m_s;
}
V relative_heading(V velocity,float angle){
    return physics::axis_rotation({0,1,0},radians(angle)).rotate(velocity/physics::norm(velocity));
}
// Measure root work on a shadow copy. Never feed the shadow state back.
struct Power {
    physics::BodyState body;
    const World* w;
    double work=0;
    int samples=0;
};
struct Inspect {
    Power* v;
    double operator()(const cudarl::pond_geometry_v1::Parameters& pond,const physics::BodyState& b,
                      const tail::Snapshot& pose) const{
        tail::StepInfo info{};
        require(tail::step(v->body,v->w->motor.targets,tail::motor_substep_s,info,{}, {},v->w->config.material),"Shadow step");
        for(int i=0;i<10;++i)require(v->body.velocity[i]==b.velocity[i],"Shadow velocity");
        for(int i=0;i<4;++i)require(v->body.angle[i]==b.angle[i],"Shadow angle");
        v->work+=info.root_work_J;
        ++v->samples;
        return tail::NativeSubstepClearance{}(pond,b,pose);
    }
};
struct ForkPoint {
    std::string group;
    int bin,control;
    World w;
};
// Rebuild exactly the previously selected southwest phase states before any intervention.
std::vector<ForkPoint> southwest(const Models& m){
    const auto& start=endurance[3];
    const auto& arch=m.starts.at(start.archived_row);
    World w{};
    chooser::initialize(w,arch,horizontal_place(start,arch),yaw_offset(start,arch),m.motor.kind,m.config);
    Actor actor(m.split_policy);
    std::map<int,World> phases;
    std::map<int,double> errors;
    for(int t=0;t<=1252;t+=4){
        if(chooser::ready(w)){
            float x[chooser::inputs];chooser::observe(w,larger_pond,x,6);
            actor.forward(x,1);
            const auto* p=actor.output();
            const auto action=std::max_element(p,p+chooser::actions)-p;
            require(chooser::accept(w,int(action)),"Invalid chooser request");
        }
        require(!w.fault,"Unexpected SW replay stop");
        const auto& b=w.motor.navigation.motion.body;
        if(t>=150&&t<1250&&tail::fast::feedback_sample(w.motor).reliable&&physics::norm(w.pose.com_velocity_m_s)<.014f){
            const double phase=atan2(b.velocity[6]/tail::gait_nominal_rate,b.angle[0])*degrees;
            const int bin=int(std::lround(phase/45.)+8)%8;
            const double err=std::abs(std::remainder(phase-45.*bin,360.));
            if(!errors.count(bin)||errors.at(bin)>err){phases.insert_or_assign(bin,w);errors[bin]=err;}
        }
        if(t<1252)chooser::advance(w,m.gait.data(),m.packed_motor.data(),larger_pond,4);
    }
    require(phases.size()==8,"Incomplete phase coverage");
    std::vector<ForkPoint> result;
    for(const auto& [i,state]:phases)result.push_back({"SW",i,state.motor.navigation.motion.controls,state});
    return result;
}
ForkPoint incident(const Models& m){
    const auto& start=endurance[0];
    const auto& arch=m.starts.at(start.archived_row);
    World w{};
    chooser::initialize(w,arch,horizontal_place(start,arch),yaw_offset(start,arch),m.motor.kind,m.config);
    Actor actor(m.split_policy);
    for(int t=0;t<=75080&&!w.fault;t+=4){
        if(chooser::ready(w)){
            float x[chooser::inputs];chooser::observe(w,larger_pond,x,6);
            const int action=pick(actor,x);
            if(t>=75080)require(action==10,"Original held action changed");
            require(chooser::accept(w,action),"Decision");
        }
        if(t==75080)return {"incident",-1,t,w};
        chooser::advance(w,m.gait.data(),m.packed_motor.data(),larger_pond,4);
    }
    throw std::runtime_error("Missing original approach");
}

// Directional groups 0..4 are odd in course error. Facing is independently
// wrapped. The last pair is sign-even but its magnitude can change over time.
constexpr int groupCol[]={0,4,8,9,10,1,11,12};
constexpr int groupBit[]={1,2,4,8,16,32,64,64};
struct Test {
    int mask, mute=-1, heads=7; // bits trim / amplitude / phase scaling
};
void writeHeader(std::ostream& f){
    f<<std::setprecision(12)<<"bin,control,phase,dir,mask,mute,heads,peak_half,peak_inst,first20_s,longest_n,power_2s,power_6p4s,"
       "work80_nJ,target0,amplitude0,rate0,trim0,last,dx_mm,dz_mm,native_steps,fault\n";
}
void run(const Models& m,const ForkPoint& s,int dir,Test test,std::ostream& f,std::ostream& trace){
    World w=s.w;
    auto& mot=w.motor;
    const bool event=s.bin<0;
    const int nativeMask=event?31:127;
    const bool raw=test.mute<0&&test.heads==7&&(test.mask==0||test.mask==nativeMask);
    const auto position0=w.pose.com_m;
    if(!event){
        w.config.desired_course_rate_rad_s=chooser::action_rate_deg_s(dir>0?14:10)*tail::pi/180.f;
        w.config.target_speed_m_s=.012f;
        const auto v=tail::fast::feedback_sample(mot).velocity_m_s;
        set_request(w,relative_heading(v,120.f));
    }
    // Donor headings have exactly the native rate integration. The minus
    // observation is computed on the current trial's own body and history.
    auto minus=mot;
    if(!event){
        auto v=tail::fast::feedback_sample(mot).velocity_m_s;
        minus.navigation.legs[0].heading=relative_heading(v,-120.f);
        tail::prepare_navigation(minus.navigation);
    }
    const int start=event?4:0;
    double peakHalf=0,peakInst=0,power=0,energy=0,work80=0,target0=0,amp0=0,rate0=0,trim0=0;
    int samples=0,first=-1,successive=0,longest=0;
    for(int k=0;k<80;k++){
        float plus[tail::navigation_inputs],other[tail::navigation_inputs],x[tail::navigation_inputs];
        tail::fast::observe_program(mot,w.config,plus);
        std::copy_n(plus,tail::navigation_inputs,other);
        if(event){
            if(k>=start&&plus[4]>1.f)for(int i:{0,4,8,9,10})other[i]*=-1.f;
        }else{
            auto& nav=mot.navigation;
            const auto h=nav.motion.request.heading;
            set_request(w,minus.navigation.legs[0].heading);
            tail::fast::observe_program(mot,w.config,other);
            set_request(w,h);
            for(int j=0;j<4;j++)tail::fast::prepare_program_request(minus,w.config);
        }
        std::copy_n(plus,tail::navigation_inputs,x);
        for(int i=0;i<8;i++)if(!(test.mask&groupBit[i]))x[groupCol[i]]=other[groupCol[i]];
        if(k>=start&&test.mute>=0){
            if(test.mute==101)x[14]*=-1.f;
            else x[test.mute]=0.f;
        }
        float mean[3]{};
        tail::steering::mean(m.motor,x,mean);
        if(test.heads!=7){
            float reference[3]{};tail::steering::mean(m.motor,plus,reference);
            for(int j=0;j<3;j++)if(!(test.heads&(1<<j)))mean[j]=reference[j];
        }
        const double initial=speed(w);
        Power p{mot.navigation.motion.body,&w};
        const auto step=tail::fast::advance_program(mot,mean,m.gait.data(),larger_pond,w.config,4,
            tail::IgnoreTurnSubstep{},Inspect{&p});
        w.pose=mot.pose;
        require(!step.fault&&step.controls==4&&p.samples==64,"Truncated or unsafe comparison");
        samples+=p.samples;
        const double half=physics::norm(tail::turn_course(mot.navigation.motion,w.pose.com_m,25))*2000.;
        if(raw)trace<<s.bin<<','<<dir<<','<<test.mask<<','<<k<<','<<initial<<','<<speed(w)<<','<<half<<','
            <<mot.targets[0]<<','<<p.work*1e9<<','<<amp(mean[1])<<','<<mean[1]<<','<<x[0]<<','<<x[1]<<','<<x[4]<<','
            <<x[8]<<','<<x[9]<<','<<x[10]<<','<<x[11]<<','<<x[12]<<','<<x[14]<<'\n';
        if(k==start){
            work80=p.work*1e9;target0=mot.targets[0];amp0=amp(mean[1]);
            rate0=expf(logf(1.5f)*tanhf(mean[2]));trim0=mot.applied_offset;
        }
        if(k>=start&&k<start+25)power+=p.work;
        energy+=p.work;peakInst=std::max(peakInst,speed(w));
        if(k>=6){
            peakHalf=std::max(peakHalf,half);
            if(half>=20.){if(first<0)first=k;longest=std::max(longest,++successive);}
            else successive=0;
        }
    }
    const auto disp=w.pose.com_m-position0;
    f<<s.bin<<','<<s.control<<','<<phase(s.w)<<','<<dir<<','<<test.mask<<','<<test.mute<<','<<test.heads<<','
     <<peakHalf<<','<<peakInst<<','<<(first<0?-1:(first+1)*.08)<<','<<longest<<','<<power*5e5<<','<<energy*1e6/6.4
     <<','<<work80<<','<<target0<<','<<amp0<<','<<rate0<<','<<trim0<<','<<speed(w)<<','
     <<disp.x*1000<<','<<disp.z*1000<<','<<samples<<','<<mot.fault<<'\n';
}
std::vector<Test> extra(int plus){
    std::vector<Test> out;
    for(int i:{0,1,2,3,4,7,8,9,10,11,12,14,101})out.push_back({plus,i});
    // Separate how the three outputs transmit individual course inputs.
    for(int bit:{1,2,4,8,16})for(int h=1;h<7;h++)out.push_back({plus-bit,-1,h});
    return out;
}
void batch(const Models& m,const ForkPoint& s,int d,const fs::path& dir,const std::vector<Test>& tests,int id){
    const auto key=std::to_string(id);
    std::ofstream f(dir/("batch-"+key+".csv")),trace(dir/("trace-"+key+".csv"));
    f.exceptions(std::ios::badbit|std::ios::failbit);
    trace.exceptions(std::ios::badbit|std::ios::failbit);
    writeHeader(f);
    trace<<std::setprecision(12)<<"bin,dir,mask,k,before,after,half,target,work,amp,logit,x0,x1,x4,x8,x9,x10,x11,x12,x14\n";
    for(const Test& t:tests)run(m,s,d,t,f,trace);
}
}
int main(int argc,char** argv)try{
    require(argc==7,"gait motor chooser evaluation_worlds new_output batch");
    Models m;
    m.gait=tail::read_navigation_weights(argv[1],tail::NavigationMode::Gait);
    m.motor=tail::steering::read_model(argv[2]);
    m.packed_motor=m.motor.weights;
    m.packed_motor.insert(m.packed_motor.end(),m.motor.frozen_skip.begin(),m.motor.frozen_skip.end());
    m.config.study=tail::steering::Study::Rate;
    m.config.material=m.motor.material;
    m.starts=tail::read_navigation_worlds(argv[4]);
    m.split_policy=cudarl::split::load(argv[3],cudarl::checkpoint::checksum(cudarl::checkpoint::read(argv[2])),
        tail::distant_map::identity,tail::dual_forecast::identity);
    require(m.motor.kind==tail::steering::Kind::ProgramNonlinear&&m.motor.material==tail::Material::Baseline,"Model binding");
    const fs::path dir=argv[5];require(fs::create_directory(dir),"Existing output");
    tail::dual_forecast::host_map(larger_pond);
    const int part=std::stoi(argv[6]);
    require(part>=0&&part<=5,"Batch out of range");
    std::vector<std::future<void>> tasks;
    if(part==5){
        const auto s=incident(m);
        auto tests=extra(31);
        for(int i=0;i<32;i++)tests.push_back({i});
        for(int j=0;j<12;j++)tasks.push_back(std::async(std::launch::async,[&,j]{
            std::vector<Test> chunk;
            for(size_t i=j;i<tests.size();i+=12)chunk.push_back(tests[i]);
            batch(m,s,-1,dir,chunk,j);
        }));
        for(auto& t:tasks)t.get();
    }else{
        auto starts=southwest(m);std::vector<Test> tests;
        if(part==4)tests=extra(127);
        else for(int i=32*part;i<32*part+32;i++)tests.push_back({i});
        for(int i=0;i<16;i++)tasks.push_back(std::async(std::launch::async,[&,i]{
            batch(m,starts[i/2],i%2?1:-1,dir,tests,i);
        }));
        for(auto& t:tasks)t.get();
    }
    std::cout<<"Completed offline batch "<<part<<" with frozen inputs.\n";
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}

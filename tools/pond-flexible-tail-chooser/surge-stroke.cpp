// Offline comparison of the same recorded command on two frozen policies.
// Reuse the archived split chooser, native starts, motor and clearance path.
#define main split_evaluator_main
#include "rate-evaluate.cpp"
#undef main

namespace {
using World=chooser::World;
using Actor=cudarl::split::CpuActor;
using Motor=tail::steering::Model;
constexpr int fork_control=75080;
constexpr double deg=180./tail::pi;
void check(bool ok,const char* why){if(!ok)throw std::runtime_error(why);}
double amp(float x){return expf(logf(2.f)*tanhf(x));}
double phaseScale(float x){return expf(logf(1.5f)*tanhf(x));}
double mm(V v){return physics::norm(v)*1000.;}
double tip(const physics::BodyState& b,const tail::Snapshot& pose){
    return 1000.*b.orientation.inverse(pose.spine_m[tail::stations]-pose.spine_m[0]).z;
}
struct Log {
    std::ofstream actions,steps;
    explicit Log(const fs::path& dir):actions(dir/"decisions.csv"),steps(dir/"substeps.csv"){
        actions.exceptions(std::ios::failbit|std::ios::badbit);
        steps.exceptions(std::ios::failbit|std::ios::badbit);
        actions<<std::setprecision(12)<<"motor,k,t,speed,beat,period,fresh,course,x8,x9,x17,trim,amplitude,phase_scale,"
          "offset,target,post_speed,work_nJ,torque_peak_uNm,at_limit,minus17_amp,minus17_scale,minus9_amp,minus9_scale,"
          "minus8_amp,plus1_amp,plus1_scale,raw_amp,raw_scale,skip_amp,skip_scale,half\n";
        steps<<std::setprecision(12)<<"motor,sample,t,root,passive,root_rate,passive_rate,tip_mm,speed_mm_s,work_nJ,torque_uNm\n";
    }
};
struct Meter {
    physics::BodyState state;
    const World* world;
    Log* log;
    int id,k;
    double work=0,peak=0;
    int n=0,limited=0;
};
struct Inspect {
    Meter* meter;
    double operator()(const cudarl::pond_geometry_v1::Parameters& pond,const physics::BodyState& b,const tail::Snapshot& p)const{
        auto& m=*meter;
        const auto gap=tail::NativeSubstepClearance{}(pond,b,p);
        if(!(gap>0))return gap;
        tail::StepInfo info{};
        check(tail::step(m.state,m.world->motor.targets,tail::motor_substep_s,info,{}, {},m.world->config.material),"Shadow step failed");
        for(int j=0;j<10;j++)check(m.state.velocity[j]==b.velocity[j],"Shadow velocity mismatch");
        for(int j=0;j<4;j++)check(m.state.angle[j]==b.angle[j],"Shadow angle mismatch");
        m.work+=info.root_work_J; ++m.n;
        m.peak=std::max(m.peak,std::abs(double(info.torque_Nm[0])));
        m.limited+=fabsf(info.torque_Nm[0])>=physics::torque;
        if(m.log){
            const int i=m.k*64+m.n;
            m.log->steps<<m.id<<','<<i<<','<<i/800.<<','<<b.angle[0]<<','<<b.angle[2]<<','<<b.velocity[6]<<','
                <<b.velocity[8]<<','<<tip(b,p)<<','<<mm(p.com_velocity_m_s)<<','<<1.e9*info.root_work_J<<','<<1.e6*info.torque_Nm[0]<<'\n';
        }
        return gap;
    }
};
struct Probe {
    const char* name;
    int first,feature,heads; // 1 trim, 2 yaw amplitude gain, 4 phase scaling
    bool previous_sign=false;
};
struct Reading {
    double power,half,measured;
    int fault;
};
Reading tick(World& w,const Models& m,const Motor& motor,int id,int k,const Probe& test,Log* log){
    auto& v=w.motor;
    const auto sample=tail::fast::feedback_sample(v);
    const double before=mm(w.pose.com_velocity_m_s),beat=mm(sample.velocity_m_s);
    const double half=mm(tail::turn_course(v.navigation.motion,w.pose.com_m,25))*2;
    float x[tail::navigation_inputs],y[3];
    tail::fast::observe_program(v,w.config,x);
    tail::steering::mean(motor,x,y);
    if(id==29 && sample.fresh)check(std::abs(x[17]-(beat-12.)/8.)<1e-5,"Wrong feedback value");
    auto predict=[&](int i,float alt,float (&out)[3]){
        const auto original=x[i];x[i]=alt;
        tail::steering::mean(motor,x,out);x[i]=original;
    };
    if(k>=test.first && test.heads && (!test.previous_sign || x[4]>1.f)){
        float alt[3];predict(test.feature,test.previous_sign?-x[test.feature]:0.f,alt);
        for(int a=0;a<3;a++)if(test.heads&(1<<a))y[a]=alt[a];
    }
    Meter meter{v.navigation.motion.body,&w,log,id,k};
    const auto r=tail::fast::advance_program(v,y,m.gait.data(),larger_pond,w.config,4,tail::IgnoreTurnSubstep{},Inspect{&meter});
    check(r.accepted_substeps==meter.n,"Meter count");
    check(!r.fault||r.fault==2,"Unexpected physical fault");
    if(r.fault)return {0,0,0,r.fault};
    check(r.controls==4&&meter.n==64,"Truncated tick");
    w.pose=v.pose;
    if(log){
        float a[3],b[3],c[3],d[3],nn[3];
        predict(17,0,a);predict(9,0,b);predict(8,0,c);
        predict(17,id==29?x[17]+.125f:0.f,d); // local +1 mm/s reading
        tail::steering::infer(motor.kind,motor.weights.data(),nullptr,x,nn);
        log->actions<<id<<','<<k<<','<<k*.08<<','<<before<<','<<beat<<','<<sample.period_s<<','<<sample.fresh<<','
            <<x[4]*90.<<','<<x[8]<<','<<x[9]<<','<<x[17]<<','<<y[0]<<','<<amp(y[1])<<','<<phaseScale(y[2])<<','
            <<v.applied_offset<<','<<v.targets[0]<<','<<mm(w.pose.com_velocity_m_s)<<','<<meter.work*1.e9<<','<<meter.peak*1.e6<<','
            <<meter.limited<<','<<amp(a[1])<<','<<phaseScale(a[2])<<','<<amp(b[1])<<','<<phaseScale(b[2])<<','
            <<amp(c[1])<<','<<amp(d[1])<<','<<phaseScale(d[2])<<','<<y[1]<<','<<y[2]<<','<<y[1]-nn[1]<<','<<y[2]-nn[2]<<','<<half<<'\n';
    }
    return {meter.work*1e6/.08,mm(tail::turn_course(v.navigation.motion,w.pose.com_m,25))*2,mm(w.pose.com_velocity_m_s),0};
}
constexpr Probe normal{"normal",0,0,0};
World prefix(const Models& m,Log& log){
    const auto& start=endurance[0];
    const auto& arch=m.starts.at(start.archived_row);
    World w{};
    chooser::initialize(w,arch,horizontal_place(start,arch),yaw_offset(start,arch),m.motor.kind,m.config);
    Actor actor(m.split_policy);
    for(int t=0;t<=fork_control;t+=4){
        if(chooser::ready(w)){
            float obs[chooser::inputs];chooser::observe(w,larger_pond,obs,6);
            actor.forward(obs,1);auto p=actor.output();
            const int a=int(std::max_element(p,p+chooser::actions)-p);
            check(chooser::accept(w,a),"Chooser");
        }
        check(!w.fault,"Prefix fault");
        if(t>=fork_control-240){
            check(w.last_action==10,"Request changed in reference window");
            if(t==fork_control)return w;
            auto copy=w;
            const auto measured=tick(copy,m,m.motor,88,(t-fork_control)/4,normal,&log);
            chooser::advance(w,m.gait.data(),m.packed_motor.data(),larger_pond,4);
            check(!measured.fault&&measured.measured==mm(w.pose.com_velocity_m_s),"Prefork instrumentation mismatch");
        }else chooser::advance(w,m.gait.data(),m.packed_motor.data(),larger_pond,4);
    }
    throw std::runtime_error("Missing prefix");
}
void branch(const Models& m,const World& start,const Motor& motor,int id,const Probe& test,Log* log,std::ofstream& out){
    auto w=start;
    if(id==29)w.config.study=motor.study;
    const auto first=w.motor.accepted_substeps;
    double at=0,peak=0,power=0,average=0,late=0,lastError=0,speed24=0;
    int over=0,n=0;
    for(int k=0;k<125;++k){
        auto r=tick(w,m,motor,id,k,test,log);
        if(r.fault)break;
        if(k>=6 && k<80)peak=std::max(peak,r.half);
        if(k<30)power+=r.power/30.;
        if(k==29)speed24=r.measured;
        if(k>=30 && k<110){
            average+=r.half;late+=r.power;over+=r.half>=20;++n;
            const auto fb=tail::fast::feedback_sample(w.motor);
            lastError=deg*tail::yaw_offset_error(fb.velocity_m_s,w.motor.navigation.motion.request.heading);
        }
        if(k==109)at=r.measured;
    }
    const double elapsed=(w.motor.accepted_substeps-first)*.00125;
    if(log){
        check(std::abs(at-(id==88?23.826573044:23.315500468))<1.e-6,"Reference incident speed mismatch");
        check(w.motor.fault==2&&std::abs(elapsed-(id==88?9.395:9.30625))<1e-7,"Reference stop mismatch");
    }
    out<<id<<','<<test.name<<','<<test.first*.08<<','<<test.feature<<','<<test.heads<<','<<power<<','<<speed24<<','
        <<peak<<','<<late/n<<','<<average/n<<','<<over<<','<<n<<','<<at<<','<<lastError<<','<<elapsed<<','<<w.motor.fault<<'\n';
}
}
int main(int argc,char** argv)try{
    check(argc==7,"gait motor88 chooser starts candidate29 new_folder");
    Models m;
    m.gait=tail::read_navigation_weights(argv[1],tail::NavigationMode::Gait);
    m.motor=tail::steering::read_model(argv[2]);
    m.packed_motor=m.motor.weights;
    m.packed_motor.insert(m.packed_motor.end(),m.motor.frozen_skip.begin(),m.motor.frozen_skip.end());
    m.config.study=tail::steering::Study::Rate;m.config.material=m.motor.material;
    m.starts=tail::read_navigation_worlds(argv[4]);
    m.split_policy=cudarl::split::load(argv[3],cudarl::checkpoint::checksum(cudarl::checkpoint::read(argv[2])),
        tail::distant_map::identity,tail::dual_forecast::identity);
    const auto candidate=tail::steering::read_model(argv[5]);
    check(m.motor.study==tail::steering::Study::RateResponse && candidate.study==tail::steering::Study::SpeedError &&
        candidate.frozen_skip==m.motor.frozen_skip && candidate.material==m.motor.material,"Model mismatch");
    const fs::path dir=argv[6];check(fs::create_directory(dir),"Existing output");
    tail::dual_forecast::host_map(larger_pond);
    Log log(dir);
    const auto start=prefix(m,log);
    check(start.config.target_speed_m_s==.012f&&std::abs(start.config.desired_course_rate_rad_s*deg+8.)<1e-5,"Wrong request");
    std::ofstream out(dir/"branches.csv");
    out.exceptions(std::ios::failbit|std::ios::badbit);
    out<<std::setprecision(12)<<"motor,case,start,feature,heads,power_first_2p4_uW,speed_2p4,peak_half_6p4,power_late_uW,"
        "late_half_mean,over20,n,speed_8p8,error_8p8,elapsed,stop\n";
    for(int id:{88,29}){
        const auto& policy=id==88?m.motor:candidate;
        branch(m,start,policy,id,normal,&log,out);
        for(int k:{4,30}){
            for(const Probe& p:std::vector<Probe>{{"no9_amp",k,9,2},{"no9_phase",k,9,4},{"no9_trim",k,9,1},
                    {"no9_all",k,9,7},{"no8_amp",k,8,2},{"previous9_amp",k,9,2,true}})
                branch(m,start,policy,id,p,nullptr,out);
        }
        if(id==29)for(int k:{0,30}){
            for(const Probe& p:std::vector<Probe>{{"no17_amp",k,17,2},{"no17_phase",k,17,4},{"no17_trim",k,17,1},{"no17_all",k,17,7}})
                branch(m,start,policy,id,p,nullptr,out);
        }
    }
    std::cout<<"Matched both native incidents, 32 diagnostic branches, no training.\n";
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}

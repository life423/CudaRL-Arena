// Offline telemetry. Reuse the Release split evaluator's native world, starts and inference.
#define main original_evaluation_main
#include "rate-evaluate.cpp"
#undef main
namespace {
using World=chooser::World;
using Actor=cudarl::split::CpuActor;
constexpr double degrees=180./tail::pi;
void require(bool condition,const char* why){if(!condition)throw std::runtime_error(why);}
double gap(const World& w){
    return tail::shoreline_clearance_m(larger_pond,w.motor.navigation.motion.body,w.pose)*1000.;
}
double speed(const World& w){return physics::norm(w.pose.com_velocity_m_s)*1000.;}
double rate(const World& w){return w.config.desired_course_rate_rad_s*degrees;}
double wrap(V from,V to){return degrees*tail::yaw_offset_error(from,to);}
int pick(Actor& actor,const float* obs){
    actor.forward(obs,1);const auto p=actor.output();
    return int(std::max_element(p,p+chooser::actions)-p);
}
float amp(float x){return expf(logf(2.f)*tanhf(x));}
float phaseFactor(float x){return expf(logf(1.5f)*tanhf(x));}
struct Meter {
    physics::BodyState body;
    const World* w;
    double work=0,drag=0,bend=0,impulseX=0,impulseZ=0,peak=0;
    int samples=0,limited=0;
};
struct Inspect {
    Meter* meter;
    double operator()(const cudarl::pond_geometry_v1::Parameters& pond,const physics::BodyState& body,const tail::Snapshot& pose) const{
        // The unmodified step is replayed on a separate copy with the decoded root
        // targets. Reject disagreement. Nothing from this meter is fed back.
        auto& m=*meter;
        physics::System system{};
        tail::assemble(m.body,{}, {},system);
        tail::StepInfo info;
        require(tail::step(m.body,m.w->motor.targets,tail::motor_substep_s,info,{}, {},m.w->config.material),"Meter step");
        for(int i=0;i<10;++i){
            require(body.velocity[i]==m.body.velocity[i],"Shadow velocity mismatch");
            m.impulseX-=double(system.R[0][i])*body.velocity[i]*tail::motor_substep_s;
            m.impulseZ-=double(system.R[2][i])*body.velocity[i]*tail::motor_substep_s;
        }
        for(int i=0;i<4;++i)require(body.angle[i]==m.body.angle[i],"Shadow angle mismatch");
        m.work+=info.root_work_J;m.drag+=info.drag_loss_J;m.bend+=info.bend_loss_J;
        m.peak=std::max(m.peak,double(std::abs(info.torque_Nm[0])));
        m.limited+=std::abs(info.torque_Nm[0])>=physics::torque;++m.samples;
        return tail::NativeSubstepClearance{}(pond,body,pose);
    }
};
struct Program {
    float input[tail::navigation_inputs]{},output[3]{};
    float offset,command;
    Program(World w,const Models& models){
        tail::fast::observe_program(w.motor,w.config,input);
        tail::steering::mean(models.motor,input,output);
        tail::fast::decode_program(w.motor,output,models.gait.data(),w.config);
        offset=w.motor.applied_offset;command=w.motor.targets[0];
    }
};
void seam(const Models& m,const World& source,int control,std::ofstream& f){
    const auto course=tail::fast::feedback_sample(source.motor);
    if(!course.reliable)return;
    auto unit=course.velocity_m_s/physics::norm(course.velocity_m_s);
    for(float angle:{-179.99f,179.99f}){
        auto w=source;
        auto& nav=w.motor.navigation;
        auto h=physics::axis_rotation({0,1,0},radians(angle)).rotate(unit);
        nav.motion.request.heading=h;nav.motion.request.terminal_velocity_m_s=h*w.config.target_speed_m_s;
        nav.legs[nav.active_leg].heading=h;
        Program p(w,m);
        f<<control<<','<<control/50.<<','<<angle<<','<<p.input[4]<<','<<p.input[8]<<','<<p.output[0]<<','
         <<p.output[1]<<','<<p.output[2]<<','<<amp(p.output[1])<<','<<phaseFactor(p.output[2])<<','<<p.offset<<','<<p.command<<'\n';
    }
}
void detail(const Models& m,World w,const fs::path& dir,int first,int intervention,const char* label,int limit){
    Actor actor(m.split_policy);
    std::ofstream f(dir/(std::string(label)+".csv")),probe;
    f.exceptions(std::ios::failbit|std::ios::badbit);
    const bool baseline=intervention==-1;
    if(baseline){
        probe.open(dir/"seam.csv");probe.exceptions(std::ios::failbit|std::ios::badbit);
        probe<<std::setprecision(10)<<"control,t,angle,e90,interaction,trim_logit,amp_logit,phase_logit,amplitude,phase_factor,applied_offset,target\n";
    }
    f<<std::setprecision(11)<<"control,time_s,action,speed_request,rate_request,inst_speed,beat_speed,reliable,period,course_error,body_error,actual_rate,offset,root,root_rate,passive,passive_rate,trim_logit,amp_logit,phase_logit,amplitude,phase_factor,next_offset,target,next_speed,next_x,next_z,work_nJ,drag_nJ,bend_nJ,peak_uNm,limited,impulse_x_nNs,impulse_z_nNs,dp_x_nNs,dp_z_nNs,samples,fault";
    for(int j=0;j<17;j++)f<<",m"<<j;
    f<<'\n';
    for(int t=first;t<limit&&!w.fault;t+=4){
        if(chooser::ready(w)){
            float x[chooser::inputs];chooser::observe(w,larger_pond,x,6);
            int a=pick(actor,x);
            if(t==74240&&intervention>=0)a=intervention;
            require(chooser::accept(w,a),"Invalid decision");
        }
        const auto& b=w.motor.navigation.motion.body;
        const auto h=w.motor.navigation.motion.request.heading;
        const auto course=tail::fast::feedback_sample(w.motor),past=tail::fast::feedback_sample(w.motor,25);
        const auto momentum=w.pose.linear_momentum_kg_m_s;
        Program p(w,m);
        if(baseline && t>=74900 && t<=75200)seam(m,w,t,probe);
        f<<t<<','<<t/50.<<','<<w.last_action<<','<<1000*w.config.target_speed_m_s<<','<<rate(w)<<','<<speed(w)<<','
         <<1000*physics::norm(course.velocity_m_s)<<','<<course.reliable<<','<<course.period_s<<','<<wrap(course.velocity_m_s,h)<<','
         <<wrap(b.orientation.rotate({1,0,0}),h)<<','<<2*wrap(past.velocity_m_s,course.velocity_m_s)<<','
         <<w.motor.applied_offset<<','<<b.angle[0]<<','<<b.velocity[6]<<','<<b.angle[2]<<','<<b.velocity[8]<<','
         <<p.output[0]<<','<<p.output[1]<<','<<p.output[2]<<','<<amp(p.output[1])<<','<<phaseFactor(p.output[2])<<','
         <<p.offset<<','<<p.command;
        Meter meter{b,&w};
        const auto step=chooser::advance(w,m.gait.data(),m.packed_motor.data(),larger_pond,4,false,Inspect{&meter});
        require(step.attempted_substeps==meter.samples&&p.command==w.motor.targets[0]&&p.offset==w.motor.applied_offset,"Motor readout mismatch");
        const auto dp=w.pose.linear_momentum_kg_m_s-momentum;
        f<<','<<speed(w)<<','<<w.pose.com_m.x<<','<<w.pose.com_m.z<<','<<1e9*meter.work<<','<<1e9*meter.drag<<','<<1e9*meter.bend<<','
         <<meter.peak*1e6<<','<<meter.limited<<','<<1e9*meter.impulseX<<','<<1e9*meter.impulseZ<<','
         <<1e9*dp.x<<','<<1e9*dp.z<<','<<meter.samples<<','<<w.fault;
        for(int j=0;j<17;j++)f<<','<<p.input[j];
        f<<'\n';
    }
}
void probe_requests(World input,int cue,const Models& m,const fs::path& out){
    std::ofstream f(out/("held-"+std::to_string(cue)+".csv"));f.exceptions(std::ios::failbit|std::ios::badbit);
    f<<std::setprecision(10)<<"action,control,start_s,t_s,speed,beat_speed,request,rate,error,clearance_mm,fault\n";
    for(int a=0;a<15;a++){
        auto w=input;
        for(int t=0;t<=600;t+=4){
            const auto fb=tail::fast::feedback_sample(w.motor);
            f<<a<<','<<t<<','<<cue/50.<<','<<t/50.<<','<<speed(w)<<','<<physics::norm(fb.velocity_m_s)*1000<<','
             <<(a<5?6:a<10?8:12)<<','<<chooser::action_rate_deg_s(a)<<','
             <<wrap(fb.velocity_m_s,w.motor.navigation.motion.request.heading)<<','<<gap(w)<<','<<w.fault<<'\n';
            if(t>=600||w.fault)break;
            if(chooser::ready(w))require(chooser::accept(w,a),"Held request");
            const auto step=chooser::advance(w,m.gait.data(),m.packed_motor.data(),larger_pond,4);
            require(!step.fault||step.fault==2||step.fault==4||step.fault==5,"Invalid held test");
        }
    }
}
void swim(const Models& m,int index,const fs::path& out){
    const auto& start=endurance[index];const auto& arch=m.starts.at(start.archived_row);
    World w{};
    chooser::initialize(w,arch,horizontal_place(start,arch),yaw_offset(start,arch),m.motor.kind,m.config);
    Actor actor(m.split_policy);
    std::ofstream file(out/(std::string(start.name)+".csv"));file.exceptions(std::ios::failbit|std::ios::badbit);
    file<<std::setprecision(10)<<"control,time_s,action,inst,beat,period,error,held_mm,pulse_mm,clearance_mm,rate_actual,desired_rate,forecast_v_inf,forecast_tau,valid,x,z";
    for(int i=0;i<chooser::inputs;i++)file<<",x"<<i;
    for(int i=0;i<15;i++)file<<",z"<<i;
    file<<'\n';
    std::map<int,World> states;
    for(int t=0;t<90000 && !w.fault;t+=4){
        if(chooser::ready(w)){
            if(index==0&&(t==73520||t==74240||t==75000||t==75080||t==75120))states.emplace(t,w);
            float input[chooser::inputs];
            chooser::observe(w,larger_pond,input,6);
            const int a=pick(actor,input);
            const auto response=tail::maneuver_room::response(a);
            auto now=tail::fast::feedback_sample(w.motor),old=tail::fast::feedback_sample(w.motor,25);
            file<<t<<','<<t/50.<<','<<a<<','<<speed(w)<<','<<physics::norm(now.velocity_m_s)*1000<<','<<now.period_s<<','
                <<wrap(now.velocity_m_s,w.motor.navigation.motion.request.heading)<<','<<80*input[35+a]<<','<<80*input[50+a]<<','
                <<gap(w)<<','<<2*wrap(old.velocity_m_s,now.velocity_m_s)<<','<<chooser::action_rate_deg_s(a)<<','
                <<response.speed_mm_s<<','<<response.speed_tau_s<<','<<now.reliable<<','<<w.pose.com_m.x<<','<<w.pose.com_m.z;
            for(float x:input)file<<','<<x;
            for(int i=0;i<15;i++)file<<','<<actor.output()[i];
            file<<'\n';
            require(chooser::accept(w,a),"Decision");
        }
        chooser::advance(w,m.gait.data(),m.packed_motor.data(),larger_pond,4);
    }
    file.close();
    require(w.fault==(index?0:2)&&w.accepted_substeps==(index?1440000:1208796),"End state mismatch");
    if(index==0){
        detail(m,states.at(73520),out,73520,-1,"actual",75600);
        detail(m,states.at(73520),out,73520,14,"reversal",75600);
        for(int t:{74240,75000,75080,75120})probe_requests(states.at(t),t,m,out);
    }
}
}
int main(int argc,char** argv)try{
    require(argc==6,"gait motor chooser evaluation_worlds new_output");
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
    std::vector<std::future<void>> tasks;
    for(int i=0;i<4;++i)tasks.push_back(std::async(std::launch::async,[&,i]{swim(m,i,dir);}));
    for(auto& task:tasks)task.get();
    std::cout<<"Four replays completed. Frozen motor and chooser.\n";
}catch(const std::exception& e){std::cerr<<e.what()<<std::endl;return 1;}

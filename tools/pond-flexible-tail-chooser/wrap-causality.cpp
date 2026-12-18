// Standalone offline intervention test. The deployed controllers and headers are unchanged.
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
double wrap(V from,V to){return degrees*tail::yaw_offset_error(from,to);}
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
struct Mode {
    const char* label;
    int signTicks=0; // After first reliable wrap. Reflect only the odd course features.
    bool fill=false; // Only the recorded gap, using velocity already present at that tick.
    bool continuous=false; // Same direction expressed as an unwrapped angle.
    float epsilon=0;
};
void reencode(float* x,float e90){
    using namespace tail::steering;
    const float old=x[CourseError90],ratio=e90/old;
    require(std::abs(old)>1.f,"Observation too far from seam");
    x[0]=-x[0]; // Both branches saturate this legacy channel at |4|.
    x[CourseError90]=e90;
    for(int j:{ErrorTimesSpeed,ErrorTimesCos2Phase,ErrorTimesSin2Phase})x[j]*=ratio;
    for(int j:{ErrorSquaredTimesPhasePosition,ErrorSquaredTimesPhaseVelocity})x[j]*=ratio*ratio;
}
void trial(std::ostream& f,const Models& m,const ForkPoint& start,int dir,int angle,Mode mode){
    auto w=start.w;
    auto& motor=w.motor;
    const bool incident=angle==0;
    const auto entry=tail::fast::feedback_sample(motor);
    require(entry.reliable,"Unreliable start");
    if(!incident){
        w.config.desired_course_rate_rad_s=chooser::action_rate_deg_s(dir>0?14:10)*tail::pi/180.f;
        w.config.target_speed_m_s=.012f;
        set_request(w,relative_heading(entry.velocity_m_s,dir*float(angle)));
    }else require(w.last_action==10&&w.config.target_speed_m_s==.012f,"Original request");
    const double startingPhase=phase(w);
    int first=-1;
    double prev=dir*double(angle?angle:175);
    for(int k=0;k<80;++k){
        auto fb=tail::fast::feedback_sample(motor);
        auto& nav=motor.navigation;
        const V shared=nav.motion.request.heading;
        // A single 80 ms observation straddles the antipode. Physics in all
        // three arms advances under precisely the same rotating target.
        if(k==0&&mode.epsilon!=0)set_request(w,relative_heading(entry.velocity_m_s,dir*(180.f+mode.epsilon)));
        const double error=wrap(fb.velocity_m_s,nav.motion.request.heading);
        const double facing=wrap(nav.motion.body.orientation.rotate({1,0,0}),nav.motion.request.heading);
        const bool filled=mode.fill&&start.control+4*k==75092;
        if(filled){
            require(!fb.fresh&&physics::norm(fb.velocity_m_s)>.003f,"Gap control mismatch");
            fb.fresh=fb.reliable=true;
        }
        float x[tail::navigation_inputs]{},mean[3]{};
        tail::steering::observe_program(nav,motor.applied_offset,fb,w.config,x);
        if(k==0&&mode.epsilon!=0)set_request(w,shared);
        if(fb.reliable){
            if(first<0 && dir*(prev-error)>300.)first=k;
            prev=error;
        }
        const bool edited=first>=0&&k-first<mode.signTicks&&fb.reliable&&dir*error< -90.;
        if(edited)reencode(x,mode.continuous?x[4]+4.f*dir:-x[4]);
        tail::steering::infer(w.motor_kind,m.packed_motor.data(),m.packed_motor.data()+563,x,mean);
        Power p{nav.motion.body,&w};
        const double before=speed(w);
        const auto step=tail::fast::advance_program(motor,mean,m.gait.data(),larger_pond,w.config,4,
            tail::IgnoreTurnSubstep{},Inspect{&p});
        w.pose=motor.pose;
        require(!step.fault||step.fault==2||step.fault==5,"Invalid physics");
        require(step.fault||(step.controls==4&&p.samples==64),"Incomplete step");
        f<<start.group<<','<<start.bin<<','<<start.control<<','<<startingPhase<<','<<dir<<','<<angle<<','
         <<mode.label<<','<<k<<','<<error<<','<<facing<<','<<fb.reliable<<','<<filled<<','<<edited<<','
         <<first<<','<<x[0]<<','<<x[1]<<','<<x[4]<<','<<amp(mean[1])<<','<<motor.targets[0]<<','<<before<<','
         <<speed(w)<<','<<physics::norm(tail::turn_course(nav.motion,w.pose.com_m,25))*2000<<','
         <<p.work*1e9<<','<<gap(w)<<','<<step.fault<<','<<p.samples<<'\n';
        if(step.fault)break;
    }
}

std::vector<ForkPoint> collect(const Models& m){
    const auto& start=endurance[0];
    const auto& arch=m.starts.at(start.archived_row);
    World w{};
    chooser::initialize(w,arch,horizontal_place(start,arch),yaw_offset(start,arch),m.motor.kind,m.config);
    Actor actor(m.split_policy);
    std::map<int,ForkPoint> selected;
    std::map<int,double> errors;
    for(int t=0;t<90000&&!w.fault;t+=4){
        if(chooser::ready(w)){
            float x[chooser::inputs];chooser::observe(w,larger_pond,x,6);
            const int action=pick(actor,x);
            if(t>=75080)require(action==10,"Original held action changed");
            require(chooser::accept(w,action),"Decision");
        }
        if(t==75080)selected.emplace(16,ForkPoint{"recorded",-1,t,w});
        if(t==75520)require(std::abs(speed(w)-23.83)<.01,"Archived peak mismatch");
        const bool open=t>=200&&t<1000,approach=t>=74500&&t<=75088;
        if((open||approach)&&tail::fast::feedback_sample(w.motor).reliable&&speed(w)<14.){
            const double phi=phase(w);
            const int bin=int(std::lround(phi/45.)+8)%8, key=bin+(open?0:8);
            const double distance=std::abs(std::remainder(phi-bin*45.,360.));
            if(!errors.count(key)||distance<errors.at(key)){
                selected.insert_or_assign(key,ForkPoint{open?"open":"approach",bin,t,w});
                errors[key]=distance;
            }
        }
        chooser::advance(w,m.gait.data(),m.packed_motor.data(),larger_pond,4);
    }
    require(w.fault==2&&w.accepted_substeps==1208796,"Recorded stop changed");
    require(selected.size()==17,"Missing phase bins");
    std::vector<ForkPoint> result;
    for(const auto& p:selected)result.push_back(p.second);
    return result;
}
void batch(const Models& m,const ForkPoint& start,const fs::path& dir){
    std::ofstream f(dir/(start.group+std::to_string(start.bin)+".csv"));
    f.exceptions(std::ios::failbit|std::ios::badbit);
    f<<std::setprecision(11)<<"source,bin,control,phase_deg,dir,angle,arm,k,error,facing,reliable,filled,edited,first_wrap,x0,x1,x4,amplitude,target,before,after,half_s_mm_s,work_nJ,clearance_mm,fault,substeps\n";
    if(start.bin==-1){
        for(Mode mode:std::vector<Mode>{{"native"},{"fill",0,true},{"one",1},{"delay",10},{"sign",80},
                  {"continuous",80,false,true},{"fill_sign",80,true},{"fill_continuous",80,true,true}})
            trial(f,m,start,-1,0,mode);
    }else for(int dir:{-1,1}){
        for(Mode mode:std::vector<Mode>{{"same",0,false,false,-.03f},{"before",0,false,false,-.01f},
                                              {"across",0,false,false,.01f}})
            trial(f,m,start,dir,180,mode);
        for(Mode mode:std::vector<Mode>{{"native"},{"one",1},{"sign",80},{"continuous",80,false,true}})
            trial(f,m,start,dir,172,mode);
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
    const auto starts=collect(m);
    std::vector<std::future<void>> tasks;
    for(size_t i=0;i<starts.size();++i)
        tasks.push_back(std::async(std::launch::async,[&,i]{batch(m,starts[i],dir);}));
    for(auto& task:tasks)task.get();
    std::cout<<"Matched original stop, completed "<<starts.size()<<" matched sets, no learning.\n";
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}

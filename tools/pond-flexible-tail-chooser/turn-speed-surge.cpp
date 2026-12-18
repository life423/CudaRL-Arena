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
void set_request(World& w,V direction){
    auto& nav=w.motor.navigation;
    nav.legs[nav.active_leg].heading=direction;
    nav.motion.request.heading=direction;
    nav.motion.request.terminal_velocity_m_s=direction*w.config.target_speed_m_s;
}
V relative_heading(V velocity,float angle){
    return physics::axis_rotation({0,1,0},radians(angle)).rotate(velocity/physics::norm(velocity));
}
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

// Hold the same requests as the recorded test. No chooser retraining and
// no world reset between the shared prefix and its motor comparisons.
void stress(std::ostream& f,const Models& m,const ForkPoint& start,int u,
            const tail::steering::Model& actor,int dir,int angle,std::ostream* trace=nullptr){
    World w=start.w;
    if(start.bin>=0){
        w.config.desired_course_rate_rad_s=chooser::action_rate_deg_s(dir>0?14:10)*tail::pi/180.f;
        w.config.target_speed_m_s=.012f;
        auto fb=tail::fast::feedback_sample(w.motor);
        set_request(w,relative_heading(fb.velocity_m_s,float(angle)));
    }else require(w.last_action==10&&w.config.target_speed_m_s==.012f,"Incident request");
    // The common approach always uses motor 88. Only the fork reads the new input.
    if(actor.study==tail::steering::Study::SpeedError
#ifdef CUDARL_SPLIT_MOTOR
       ||actor.study==tail::steering::Study::Split
#endif
    )w.config.study=actor.study;
    const auto before=w.motor.accepted_substeps;
    double peak=0,minGap=1.e6,atPeakTime=0;
    const int n=start.bin<0?125:80;
    if(trace)*trace<<std::setprecision(12)<<"elapsed_s,speed_mm_s,half_mm_s,whole_beat_mm_s,course_error_deg,"
        "fresh,dx_mm,dz_mm,clearance_mm,trim,amplitude,phase_scale\n";
    for(int k=0;k<n;k++){
        float x[tail::navigation_inputs],mean[3];
        tail::fast::observe_program(w.motor,w.config,x);
        tail::steering::mean(actor,x,mean);
        auto step=tail::fast::advance_program(w.motor,mean,m.gait.data(),larger_pond,w.config,4);
        w.pose=w.motor.pose;
        require(!step.fault||step.fault==2,"Non-clearance stop in surge replay");
        if(step.fault)break;
        if(trace){
            const auto fb=tail::fast::feedback_sample(w.motor);
            const auto& motion=w.motor.navigation.motion;
            const auto delta=w.pose.com_m-start.w.pose.com_m;
            *trace<<(k+1)*.08<<','<<speed(w)<<','<<physics::norm(tail::turn_course(motion,w.pose.com_m,25))*2000.
                  <<','<<physics::norm(fb.velocity_m_s)*1000.<<',';
            if(fb.reliable)*trace<<tail::yaw_offset_error(fb.velocity_m_s,motion.request.heading)*degrees;
            *trace<<','<<fb.fresh<<','<<delta.x*1000.<<','<<delta.z*1000.<<','
                  <<1000.*tail::shoreline_clearance_m(larger_pond,motion.body,w.pose)<<','<<w.motor.applied_offset<<','
                  <<expf(logf(2.f)*tanhf(mean[1]))<<','<<expf(logf(1.5f)*tanhf(mean[2]))<<'\n';
        }
        if(k>=6&&k<80)peak=std::max(peak,double(physics::norm(
            tail::turn_course(w.motor.navigation.motion,w.pose.com_m,25))*2000));
        if(k==109)atPeakTime=speed(w);
        minGap=std::min(minGap,1000.*tail::shoreline_clearance_m(larger_pond,w.motor.navigation.motion.body,w.pose));
    }
    f<<u<<','<<start.bin<<','<<dir<<','<<angle<<','<<peak<<',';
    if(atPeakTime>0)f<<atPeakTime;
    f<<','<<minGap<<','<<(w.motor.accepted_substeps-before)*.00125<<','<<w.motor.fault<<'\n';
}
}
int main(int argc,char** argv)try{
    require(argc>=7,"gait motor chooser evaluation_worlds new_output candidate_folder [--continued-from|--split-parent actor] [updates...]");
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
    const bool continued=argc>=10&&std::string(argv[7])=="--continued-from";
    const bool split=argc>=10&&std::string(argv[7])=="--split-parent";
    // Only the post-fork actor changes. The incident and phase starts below
    // must still be reconstructed with the original packed motor and chooser.
    auto expected=m.motor;
#ifdef CUDARL_SPLIT_MOTOR
    require(split,"Split comparison requires --split-parent and at least one update");
    const auto parent=tail::steering::read_model(argv[8]);
    require(parent.study==tail::steering::Study::SpeedError&&parent.frozen_skip==m.motor.frozen_skip&&
            parent.material==m.motor.material&&parent.frozen_base==m.motor.frozen_base,"Split parent mismatch");
    expected=tail::steering::initial_program_model(parent,tail::steering::Study::Split);
    auto projected=parent.frozen_skip;
    require(projected.size()==96&&tail::navigation_inputs==31,"Split skip dimensions");
    for(int row=1;row<=2;++row)for(int col=0;col<31;++col)
        if(col!=5&&col!=6&&col!=13&&col!=15&&col!=16&&col!=17)projected[row*31+col]=0.f;
    require(expected.kind==tail::steering::Kind::Split&&expected.study==tail::steering::Study::Split&&
            expected.frozen_skip==projected,"Incorrect split projection");
    const auto initial=tail::steering::read_model((fs::path(argv[6])/"actor-0.bin").string());
    require(initial.kind==expected.kind&&initial.study==expected.study&&initial.weights==expected.weights&&
            initial.material==expected.material&&initial.frozen_base==expected.frozen_base&&
            initial.frozen_skip==expected.frozen_skip,"Initial split controller mismatch");
#else
    require(!split,"Rebuild the replay for split motor checkpoints");
#endif
    const fs::path dir=argv[5];require(fs::create_directory(dir),"Existing output");
    tail::dual_forecast::host_map(larger_pond);
    const auto held=incident(m);
    const auto phases=southwest(m);
    std::vector<std::future<void>> tasks;
    std::vector<int> updates;
    if(argc==7)updates={0,2,11,16};
    else for(int i=(continued||split)?9:7;i<argc;++i){
        const int u=std::stoi(argv[i]);
        require(u>=0&&std::find(updates.begin(),updates.end(),u)==updates.end(),"Invalid update list");
        updates.push_back(u);
    }
    for(int u:updates)tasks.push_back(std::async(std::launch::async,[&,u]{
        const auto actor=tail::steering::read_model((fs::path(argv[6])/("actor-"+std::to_string(u)+".bin")).string());
        require(actor.kind==expected.kind&&actor.material==expected.material&&actor.frozen_skip==expected.frozen_skip&&
                (!split||(actor.study==expected.study&&actor.frozen_base==expected.frozen_base)),"Incompatible candidate");
        if(u==0&&!split){
            const auto initial=continued?tail::steering::read_model(argv[8]):tail::steering::initial_program_model(m.motor,actor.study);
            require(actor.weights==initial.weights,"Initial controller mismatch");
        }
        std::ofstream f(dir/("surge-"+std::to_string(u)+".csv"));
        f.exceptions(std::ios::badbit|std::ios::failbit);
        f<<std::setprecision(11)<<"update,phase,dir,initial_error,peak_6p4,speed_at_1510p4,min_accepted_endpoint_mm,elapsed_s,fault\n";
        std::ofstream trace(dir/("timeline-"+std::to_string(u)+".csv"));
        trace.exceptions(std::ios::badbit|std::ios::failbit);
        stress(f,m,held,u,actor,-1,0,&trace);
        for(const auto& start:phases)for(int d:{-1,1})for(int a:{120,-120})stress(f,m,start,u,actor,d,a);
    }));
    for(auto& task:tasks)task.get();
    return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}

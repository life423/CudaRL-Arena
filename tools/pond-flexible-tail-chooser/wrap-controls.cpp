// Standalone offline intervention test. The deployed controllers and headers are unchanged.
#define main original_evaluation_main
#include "rate-evaluate.cpp"
#undef main
namespace {
using World=chooser::World;
using Actor=cudarl::split::CpuActor;
constexpr double degrees=180./tail::pi;
void require(bool condition,const char* why){if(!condition)throw std::runtime_error(why);}

// Run the unchanged chooser more densely than the archived 800 ms log.
// A separate factorial control varies target side independently of rotation.
void report(std::ostream& out,const World& w,int bin,int angle,int direction,int k){
    const auto& nav=w.motor.navigation;
    const auto& b=nav.motion.body;
    const auto feedback=tail::fast::feedback_sample(w.motor);
    const auto half=tail::turn_course(nav.motion,w.pose.com_m,25);
    out<<bin<<','<<angle<<','<<direction<<','<<k<<','<<nav.motion.controls<<','<<w.last_action<<','
       <<w.config.target_speed_m_s*1000<<','<<w.config.desired_course_rate_rad_s*degrees<<','
       <<atan2(b.velocity[6]/tail::gait_nominal_rate,b.angle[0])*degrees<<','
       <<feedback.reliable<<','<<tail::yaw_offset_error(feedback.velocity_m_s,nav.motion.request.heading)*degrees<<','
       <<tail::yaw_offset_error(b.orientation.rotate({1,0,0}),nav.motion.request.heading)*degrees<<','
       <<physics::norm(w.pose.com_velocity_m_s)*1000<<','<<physics::norm(half)*2000<<','
       <<physics::norm(feedback.velocity_m_s)*1000<<','<<w.fault<<'\n';
}
void run_sw(const Models& m,const fs::path& dir){
    const auto& start=endurance[3];
    const auto& arch=m.starts.at(start.archived_row);
    World w{};
    chooser::initialize(w,arch,horizontal_place(start,arch),yaw_offset(start,arch),m.motor.kind,m.config);
    Actor actor(m.split_policy);
    std::map<int,World> phases;
    std::map<int,double> errors;
    std::ofstream out(dir/"southwest.csv");
    out.exceptions(std::ios::badbit|std::ios::failbit);
    out<<std::setprecision(11)<<"bin,angle,dir,k,control,action,requested_speed,rate,phase,reliable,error,facing,speed,half,beat,fault\n";
    for(int t=0;t<=6800;t+=4){
        if(chooser::ready(w)){
            float x[chooser::inputs];chooser::observe(w,larger_pond,x,6);
            actor.forward(x,1);
            const auto* p=actor.output();
            const auto action=std::max_element(p,p+chooser::actions)-p;
            require(chooser::accept(w,int(action)),"Invalid chooser request");
        }
        require(!w.fault,"Unexpected SW replay stop");
        report(out,w,-1,0,0,t/4);
        const auto& b=w.motor.navigation.motion.body;
        if(t>=150&&t<1250&&tail::fast::feedback_sample(w.motor).reliable&&physics::norm(w.pose.com_velocity_m_s)<.014f){
            const double phase=atan2(b.velocity[6]/tail::gait_nominal_rate,b.angle[0])*degrees;
            const int bin=int(std::lround(phase/45.)+8)%8;
            const double err=std::abs(std::remainder(phase-45.*bin,360.));
            if(!errors.count(bin)||errors.at(bin)>err){phases.insert_or_assign(bin,w);errors[bin]=err;}
        }
        if(t<6800)chooser::advance(w,m.gait.data(),m.packed_motor.data(),larger_pond,4);
    }
    require(phases.size()==8,"Incomplete phase coverage");
    for(const auto& [bin,initial]:phases)for(int angle:{-150,-120,120,150})for(int d:{-1,1}){
        World v=initial;
        const int a=d<0?10:14;
        // Initial target only. All later rotations are native, and all observations unmodified.
        const auto vel=tail::fast::feedback_sample(v.motor).velocity_m_s;
        auto h=physics::axis_rotation({0,1,0},radians(float(angle))).rotate(vel/physics::norm(vel));
        auto& nav=v.motor.navigation;
        nav.legs[nav.active_leg].heading=h;
        nav.motion.request.heading=h;
        nav.motion.request.terminal_velocity_m_s=h*.012f;
        v.last_action=a;v.config.target_speed_m_s=.012f;
        v.config.desired_course_rate_rad_s=chooser::action_rate_deg_s(a)*tail::pi/180.f;
        for(int k=0;k<=80;++k){
            if(chooser::ready(v))require(chooser::accept(v,a),"Invalid held request");
            report(out,v,bin,angle,d,k);
            if(v.fault||k==80)break;
            chooser::advance(v,m.gait.data(),m.packed_motor.data(),larger_pond,4);
        }
        require(!v.fault,"Unexpected control stop");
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
    run_sw(m,dir);
    std::cout<<"Completed SW replay and 64 fixed request comparisons.\n";
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}

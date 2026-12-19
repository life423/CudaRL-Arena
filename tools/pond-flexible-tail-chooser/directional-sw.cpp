// Standalone offline intervention test. The deployed controllers and headers are unchanged.
#define main original_evaluation_main
#include "rate-evaluate.cpp"
#undef main
namespace {
using World=chooser::World;
using Actor=cudarl::split::CpuActor;
constexpr double degrees=180./tail::pi;
void require(bool condition,const char* why){if(!condition)throw std::runtime_error(why);}

// Independent replay of a natural speed increase away from the angle wrap.
// Use the original sequence of decisions for every branch, including the reversal.
void compare(const Models& m,const fs::path& dir){
    const auto& start=endurance[3];
    const auto& arch=m.starts.at(start.archived_row);
    World w{};
    chooser::initialize(w,arch,horizontal_place(start,arch),yaw_offset(start,arch),m.motor.kind,m.config);
    Actor actor(m.split_policy);
    std::map<int,tail::steering::Config> commands;
    World fork;
    for(int t=0;t<6520;t+=4){
        if(chooser::ready(w)){
            float obs[chooser::inputs];chooser::observe(w,larger_pond,obs,6);
            actor.forward(obs,1);
            const auto* z=actor.output();
            require(chooser::accept(w,int(std::max_element(z,z+chooser::actions)-z)),"Chooser request");
        }
        if(t==6000)fork=w;
        if(t>=6000)commands.emplace(t,w.config);
        chooser::advance(w,m.gait.data(),m.packed_motor.data(),larger_pond,4);
        require(!w.fault,"Unexpected replay stop");
    }
    std::ofstream f(dir/"sw.csv");
    f.exceptions(std::ios::failbit|std::ios::badbit);
    f<<std::setprecision(12)<<"mute,outputs,control,error,requested,rate,x9,amp,raw,linear,nonlinear,half,speed,target\n";
    for(int mute:{-1,0,1,2,3,4,7,8,9,10,11,12,14})for(int outputs:{7,1,2,4}){
        if(outputs!=7&&mute!=9)continue;
        auto v=fork.motor;
        for(const auto& [t,cfg]:commands){
            float x[tail::navigation_inputs],mean[3],changed[3],nonlinear[3];
            tail::fast::observe_program(v,cfg,x);
            tail::steering::mean(m.motor,x,mean);
            const float x9=x[9],error=x[4]*90.f;
            if(mute>=0)x[mute]=0;
            tail::steering::mean(m.motor,x,changed);
            tail::steering::infer(m.motor.kind,m.motor.weights.data(),nullptr,x,nonlinear);
            for(int j=0;j<3;j++)if(outputs&(1<<j))mean[j]=changed[j];
            const auto step=tail::fast::advance_program(v,mean,m.gait.data(),larger_pond,cfg,4);
            require(!step.fault&&step.accepted_substeps==64,"Invalid comparison");
            f<<mute<<','<<outputs<<','<<t<<','<<error<<','<<cfg.target_speed_m_s*1000<<','<<cfg.desired_course_rate_rad_s*degrees
             <<','<<x9<<','<<expf(logf(2.f)*tanhf(mean[1]))<<','<<mean[1]<<','<<changed[1]-nonlinear[1]<<','<<nonlinear[1]
             <<','<<physics::norm(tail::turn_course(v.navigation.motion,v.pose.com_m,25))*2000<<','
             <<physics::norm(v.pose.com_velocity_m_s)*1000<<','<<v.targets[0]<<'\n';
        }
    }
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
    compare(m,dir);
    std::cout<<"Verified frozen Southwest sequence, 16 input and output tests.\n";
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}

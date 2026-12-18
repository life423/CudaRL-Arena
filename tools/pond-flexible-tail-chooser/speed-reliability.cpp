// Secondary, read-only sensor checks. The alternate logits never drive a world.
#define main original_evaluator_main
#include "rate-evaluate.cpp"
#undef main
int main(int argc,char** argv)try{
    if(argc!=6)throw std::runtime_error("Expected frozen bundle inputs and unused output");
    const fs::path out=argv[5];
    if(!fs::create_directory(out))throw std::runtime_error("Existing output");
    const auto gait=tail::read_navigation_weights(argv[1],tail::NavigationMode::Gait);
    const auto motor=tail::steering::read_model(argv[2]);
    auto packed=motor.weights;packed.insert(packed.end(),motor.frozen_skip.begin(),motor.frozen_skip.end());
    const auto split=cudarl::split::load(argv[3],cudarl::checkpoint::checksum(cudarl::checkpoint::read(argv[2])),
        tail::distant_map::identity,tail::dual_forecast::identity);
    cudarl::split::CpuActor actor(split),sensitivity(split);
    const auto starts=tail::read_navigation_worlds(argv[4]);
    const auto& arch=starts.at(endurance.front().archived_row);
    chooser::World w{};
    tail::steering::Config cfg;cfg.material=motor.material;cfg.study=tail::steering::Study::Rate;
    chooser::initialize(w,arch,horizontal_place(endurance.front(),arch),yaw_offset(endurance.front(),arch),motor.kind,cfg);
    std::ofstream logits(out/"responses.csv"),held(out/"freshness.csv");
    logits.exceptions(std::ios::failbit|std::ios::badbit);held.exceptions(std::ios::failbit|std::ios::badbit);
    logits<<std::setprecision(10)<<"control,scenario,action,score_10,score_14,score_9,held_10,beat\n";
    held<<std::setprecision(10)<<"start,action,control,reliable,fresh,age_s,period_s,beat,speed,error,amp,applied_trim,target\n";
    std::map<int,chooser::World> branches;
    for(int t=0;t<90000&&!w.fault;t+=4){
        if(chooser::ready(w)){
            float x[chooser::inputs];chooser::observe(w,larger_pond,x,6);
            actor.forward(x,1);const float* p=actor.output();
            int action=int(std::max_element(p,p+15)-p);
            if(t==75000||t==75080)branches.emplace(t,w);
            if(t>=73520){
                for(const auto& which:{"original","held10_zero","held10_min","no_forecasts","no_error","no_speed"}){
                    const std::string name=which;
                    float z[chooser::inputs];std::copy(x,x+chooser::inputs,z);
                    if(name=="held10_zero")z[45]=0;
                    if(name=="held10_min")z[45]=-1;
                    if(name=="no_forecasts")std::fill(z+35,z+65,0);
                    if(name=="no_error")z[28]=0;
                    if(name=="no_speed")z[4]=0;
                    sensitivity.forward(z,1);const auto* y=sensitivity.output();
                    logits<<t<<','<<name<<','<<(std::max_element(y,y+15)-y)<<','<<y[10]<<','<<y[14]<<','<<y[9]<<','<<z[45]*80<<','<<z[4]*8<<'\n';
                }
            }
            if(!chooser::accept(w,action))throw std::runtime_error("Invalid choice");
        }
        chooser::advance(w,gait.data(),packed.data(),larger_pond,4);
    }
    if(w.fault!=2||w.accepted_substeps!=1208796)throw std::runtime_error("Recorded stop changed");
    for(const auto& [start,state]:branches)for(int a=0;a<15;++a){
        auto v=state;
        for(int t=0;t<=600&&!v.fault;t+=4){
            if(chooser::ready(v)&&!chooser::accept(v,a))throw std::runtime_error("Invalid request");
            const auto s=tail::fast::feedback_sample(v.motor);
            const auto& b=v.motor.beat_feedback;
            float x[tail::navigation_inputs],p[3];
            tail::fast::observe_program(v.motor,v.config,x);tail::steering::mean(motor,x,p);
            auto calc=v.motor;tail::fast::decode_program(calc,p,gait.data(),v.config);
            held<<start<<','<<a<<','<<t<<','<<s.reliable<<','<<s.fresh<<','<<(b.controls*16-b.last_valid_sample)/800.
                <<','<<s.period_s<<','<<physics::norm(s.velocity_m_s)*1000<<','<<physics::norm(v.pose.com_velocity_m_s)*1000
                <<','<<tail::yaw_offset_error(s.velocity_m_s,v.motor.navigation.motion.request.heading)*180./tail::pi
                <<','<<expf(logf(2.f)*tanhf(p[1]))<<','<<calc.applied_offset<<','<<calc.targets[0]<<'\n';
            if(t<600)chooser::advance(v,gait.data(),packed.data(),larger_pond,4);
        }
    }
    std::cout<<"Frozen sensitivity only. Matched stop.\n";
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}

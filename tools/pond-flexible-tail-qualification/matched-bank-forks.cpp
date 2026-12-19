#define CUDARL_MIRROR_CAPTURE_NO_MAIN
#include "mirror-capture.cpp"

using namespace mirror_capture;
struct Expected { int control, action; double x,y,z; };
int pick(const navchooser::World& w, cudarl::nn::CpuMlp<float>& actor, int mode) {
    float obs[navchooser::inputs]; navchooser::observe(w,larger_pond,obs,mode); actor.forward(obs,1);
    return int(std::max_element(actor.output(),actor.output()+navchooser::actions)-actor.output());
}
void step(navchooser::World& w,int action,const Models& m) {
    require(navchooser::accept(w,action),"action rejected");
    while(!navchooser::ready(w)&&!w.fault)
        navchooser::advance(w,m.gait.data(),m.packed_motor.data(),larger_pond,4);
    require(!w.fault || w.fault==navchooser::Clearance || w.fault==navchooser::PoseEnvelope || w.fault==navchooser::CueUnavailable,"unexpected fault");
}
#ifndef CUDARL_MATCHED_FORKS_NO_MAIN
int main(int argc,char** argv) { try {
    require(argc==8,"Expected GAIT MOTOR CHOOSER STARTS SAVED-DECISIONS OUTPUT DEPTH");
    Models m; m.gait=tail::read_navigation_weights(argv[1],tail::NavigationMode::Gait);
    m.motor=steering::read_model(argv[2]); m.config.study=steering::Study::Rate;
    m.config.material=m.motor.material; m.packed_motor=m.motor.weights;
    m.packed_motor.insert(m.packed_motor.end(),m.motor.frozen_skip.begin(),m.motor.frozen_skip.end());
    m.policy=navchooser::read_weights(argv[3],&m.distant_feedback); m.starts=tail::read_navigation_worlds(argv[4]);
    require(m.distant_feedback==2 && m.starts.size()==12,"model mismatch");
    std::ifstream saved(argv[5]); require(bool(saved),"missing decisions");
    std::map<std::pair<std::string,int>,Expected> expected; std::string line; std::getline(saved,line);
    while(std::getline(saved,line)) { std::vector<std::string> cols; std::stringstream ss(line); std::string s;
        while(std::getline(ss,s,',')) cols.push_back(s);
        if(cols.size()<26) throw std::runtime_error("malformed decision");
        Expected e{std::stoi(cols[3]),std::stoi(cols[23]),std::stod(cols[5]),std::stod(cols[6]),std::stod(cols[7])};
        expected[{cols[0],e.control}]=e;
    }
    fs::path out=fs::u8path(argv[6]); require(!fs::exists(out),"output exists"); fs::create_directories(out);
    std::ofstream rows(out/"branches.csv"), proof(out/"prefix.csv"); rows<<std::setprecision(12); proof<<std::setprecision(12);
    rows<<"fixture,fork_s,original_action,branch_action,request_rate,request_speed,post_s,fault,min_native_gap_mm,final_x,final_z,attempted_substeps,accepted_substeps,optimizer_updates\n";
    proof<<"fixture,control,time_s,saved_action,actual_action,max_position_error_m,native_gap_mm,local_shore_gap_mm\n";
    cudarl::nn::CpuMlp<float> actor(navchooser::actor_spec()); actor.params()=m.policy;
    int depth=std::stoi(argv[7]); uint64_t total=0; int count=0, forks=0;
    for(auto spec:{FixtureSpec{8,-1},FixtureSpec{9,1}}) for(int mirror=0;mirror<2;++mirror) {
        const std::string name="d"+std::to_string(depth)+"_phase"+std::to_string(spec.phase)+"_north_tangent_"+
            (spec.direction>0?"east":"west")+(mirror?"_mirror_south":"_original_north");
        auto fixture=close_shore_fixture(m,spec.phase,1,spec.direction,name.c_str()); const auto& src=m.starts.at(spec.phase);
        navchooser::World world{}; navchooser::initialize(world,src,horizontal_place(fixture,src),yaw_offset(fixture,src),m.motor.kind,m.config);
        if(mirror) reflect_initialized(world);
        while(!navchooser::ready(world)&&!world.fault) { auto s=navchooser::advance(world,m.gait.data(),m.packed_motor.data(),larger_pond,4); total+=s.attempted_substeps; }
        require(!world.fault,"warmup fault");
        while(!world.fault && world.motor.navigation.motion.controls<=200) {
            int control=world.motor.navigation.motion.controls, chosen=pick(world,actor,m.distant_feedback);
            auto it=expected.find({name,control}); require(it!=expected.end(),"missing expected state"); auto e=it->second;
            double error=std::max({std::abs(world.pose.com_m.x-e.x),std::abs(world.pose.com_m.y-e.y),std::abs(world.pose.com_m.z-e.z)});
            proof<<name<<','<<control<<','<<control*.02<<','<<e.action<<','<<chosen<<','<<error<<','
                <<1000*tail::submerged_gap_m(larger_pond,world.motor.navigation.motion.body,world.pose)<<','
                <<1000*tail::shoreline_clearance_m(larger_pond,world.motor.navigation.motion.body,world.pose)<<'\n';
            require(error<1.e-8 && chosen==e.action,"saved prefix mismatch");
            if(control==120 || control==160 || control==200) {
                for(int action=0;action<15;++action) {
                    auto branch=world; auto start=branch.attempted_substeps;
                    step(branch,action,m);
                    while(!branch.fault && branch.motor.navigation.motion.controls < control+1000)
                        step(branch,pick(branch,actor,m.distant_feedback),m);
                    auto attempted=branch.attempted_substeps-start; total+=attempted;
                    double duration=(branch.accepted_substeps-world.accepted_substeps)/800.;
                    rows<<name<<','<<control*.02<<','<<chosen<<','<<action<<','<<navchooser::action_rate_deg_s(action)<<','
                        <<(action/5==0?6:action/5==1?8:12)<<','<<duration<<','<<branch.fault<<','<<1000*branch.min_gap_m<<','
                        <<branch.pose.com_m.x<<','<<branch.pose.com_m.z<<','<<attempted<<','
                        <<branch.accepted_substeps-world.accepted_substeps<<",0\n";
                    ++forks; require(total<10000000,"substep cap exceeded");
                }
            }
            auto before=world.attempted_substeps; step(world,chosen,m); total+=world.attempted_substeps-before;
        }
        require(world.fault==navchooser::Clearance,"original did not reproduce clearance stop"); ++count;
    }
    require(count==4,"missing fixtures");
    std::ofstream manifest(out/"manifest.json"); manifest<<"{\"schema\":1,\"depth_mm\":"<<depth<<",\"fixtures\":"<<count<<",\"branches\":"<<forks<<",\"branch_horizon_s\":20,\"attempted_substeps\":"<<total<<",\"max_attempted_substeps\":10000000,\"optimizer_updates\":0,\"resets\":0}\n";
    return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 2;}}
#endif

#define CUDARL_MATCHED_FORKS_NO_MAIN
#include "matched-bank-forks.cpp"

int main(int argc,char** argv){try{
    require(argc==8,"Expected GAIT MOTOR CHOOSER STARTS PRIOR-DECISIONS OUTPUT DEPTH");
    Models m;m.gait=tail::read_navigation_weights(argv[1],tail::NavigationMode::Gait);
    m.motor=steering::read_model(argv[2]);m.config.study=steering::Study::Rate;m.config.material=m.motor.material;
    m.packed_motor=m.motor.weights;m.packed_motor.insert(m.packed_motor.end(),m.motor.frozen_skip.begin(),m.motor.frozen_skip.end());
    m.policy=navchooser::read_weights(argv[3],&m.distant_feedback);m.starts=tail::read_navigation_worlds(argv[4]);
    require(m.distant_feedback==2 && m.starts.size()==12,"model mismatch");
    std::ifstream saved(argv[5]);require(bool(saved),"missing prior decisions");
    std::map<std::pair<std::string,int>,Expected> expected;std::string line;std::getline(saved,line);
    while(std::getline(saved,line)){std::vector<std::string> c;std::stringstream ss(line);std::string v;while(std::getline(ss,v,','))c.push_back(v);
        require(c.size()>=26,"malformed prior row");Expected e{std::stoi(c[3]),std::stoi(c[23]),std::stod(c[5]),std::stod(c[6]),std::stod(c[7])};expected[{c[0],e.control}]=e;}
    const fs::path out=fs::u8path(argv[6]);require(!fs::exists(out),"output exists");fs::create_directories(out);
    std::ofstream table(out/"episodes.csv"),trace(out/"decisions.csv"),prefix(out/"prefix.csv");
    table<<std::setprecision(12)<<"fixture,simulated_s,decision_count,fault,min_local_gap_mm,min_broad_gap_mm,attempted,accepted,optimizer_updates\n";
    trace<<std::setprecision(12)<<"fixture,time_s,x,y,z,action,rate_deg_s,speed_mm_s,broad_gap_mm,local_gap_mm\n";
    prefix<<std::setprecision(12)<<"fixture,control,prior_action,action,max_com_error_m\n";
    cudarl::nn::CpuMlp<float> actor(navchooser::actor_spec());actor.params()=m.policy;
    int depth=std::stoi(argv[7]),cases=0;uint64_t attempted=0,accepted=0;
    for(auto spec:{FixtureSpec{8,-1},FixtureSpec{9,1}})for(int mirror=0;mirror<2;++mirror){
        const std::string name="d"+std::to_string(depth)+"_phase"+std::to_string(spec.phase)+"_north_tangent_"+(spec.direction>0?"east":"west")+(mirror?"_mirror_south":"_original_north");
        const auto fixture=close_shore_fixture(m,spec.phase,1,spec.direction,name.c_str());const auto& src=m.starts.at(spec.phase);
        navchooser::World w{};navchooser::initialize(w,src,horizontal_place(fixture,src),yaw_offset(fixture,src),m.motor.kind,m.config);if(mirror)reflect_initialized(w);
        while(!navchooser::ready(w)&&!w.fault)navchooser::advance(w,m.gait.data(),m.packed_motor.data(),larger_pond,4);
        double broad_min=1;int n=0;
        while(!w.fault && w.motor.navigation.motion.controls<6000){
            const int control=w.motor.navigation.motion.controls,action=pick(w,actor,m.distant_feedback);
            const auto broad=tail::submerged_gap_m(larger_pond,w.motor.navigation.motion.body,w.pose);
            const auto local=tail::motion_wet_gap_m(larger_pond,w.motor.navigation.motion.body,w.pose);
            broad_min=std::min(broad_min,broad);
            auto old=expected.find({name,control});if(old!=expected.end()){
                const auto& e=old->second;double error=std::max({std::abs(w.pose.com_m.x-e.x),std::abs(w.pose.com_m.y-e.y),std::abs(w.pose.com_m.z-e.z)});
                prefix<<name<<','<<control<<','<<e.action<<','<<action<<','<<error<<'\n';
                require(action==e.action && error<1e-8,"local path diverged before old guard");}
            trace<<name<<','<<control*.02<<','<<w.pose.com_m.x<<','<<w.pose.com_m.y<<','<<w.pose.com_m.z<<','<<action<<','<<navchooser::action_rate_deg_s(action)<<','<<(action/5==0?6:action/5==1?8:12)<<','<<1000*broad<<','<<1000*local<<'\n';
            step(w,action,m);++n;require(w.attempted_substeps<=96001,"episode substep cap exceeded");
        }
        require(!w.fault||w.fault==navchooser::Clearance,"unexpected fault");
        table<<name<<','<<w.accepted_substeps/800.<<','<<n<<','<<w.fault<<','<<1000*w.min_gap_m<<','<<1000*broad_min<<','<<w.attempted_substeps<<','<<w.accepted_substeps<<",0\n";
        attempted+=w.attempted_substeps;accepted+=w.accepted_substeps;++cases;
    }
    require(cases==4,"wrong case count");std::ofstream manifest(out/"manifest.json");manifest<<"{\"depth_mm\":"<<depth<<",\"episodes\":"<<cases<<",\"horizon_s\":120,\"attempted_substeps\":"<<attempted<<",\"accepted_substeps\":"<<accepted<<",\"optimizer_updates\":0,\"resets\":0}\n";return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 2;}}

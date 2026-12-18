#define CUDARL_MATCHED_FORKS_NO_MAIN
#include "matched-bank-forks.cpp"
#include "rl/flexible_tail_dual_forecast.h"

int main(int argc,char** argv) { try {
    require(argc==8,"Expected GAIT MOTOR CHOOSER STARTS SAVED-DECISIONS OUTPUT DEPTH");
    Models m; m.gait=tail::read_navigation_weights(argv[1],tail::NavigationMode::Gait);
    m.motor=steering::read_model(argv[2]);m.config.study=steering::Study::Rate;m.config.material=m.motor.material;
    m.packed_motor=m.motor.weights;m.packed_motor.insert(m.packed_motor.end(),m.motor.frozen_skip.begin(),m.motor.frozen_skip.end());
    m.policy=navchooser::read_weights(argv[3],&m.distant_feedback);m.starts=tail::read_navigation_worlds(argv[4]);
    require(m.distant_feedback==2 && m.starts.size()==12,"model mismatch");
    std::ifstream saved(argv[5]);require(bool(saved),"missing saved decisions");
    std::map<std::pair<std::string,int>,Expected> expected;std::string line;std::getline(saved,line);
    while(std::getline(saved,line)){std::vector<std::string> c;std::stringstream ss(line);std::string v;while(std::getline(ss,v,','))c.push_back(v);
        require(c.size()>=26,"malformed decision");Expected e{std::stoi(c[3]),std::stoi(c[23]),std::stod(c[5]),std::stod(c[6]),std::stod(c[7])};expected[{c[0],e.control}]=e;}
    fs::path out=fs::u8path(argv[6]);require(!fs::exists(out),"output exists");fs::create_directories(out);
    std::ofstream forecasts(out/"forecasts.csv"),proof(out/"prefix.csv");forecasts<<std::setprecision(12);proof<<std::setprecision(12);
    forecasts<<"fixture,control,action,chosen_action,maneuver_valid,maneuver_held_gap_mm,dual_valid,dual_held_gap_mm,dual_pulse_gap_mm,curved_valid,curved_loss_s,curved_min_gap_mm\n";
    proof<<"fixture,control,saved_action,reconstructed_action,max_position_error_m\n";
    cudarl::nn::CpuMlp<float> actor(navchooser::actor_spec());actor.params()=m.policy;
    const int depth=std::stoi(argv[7]);uint64_t attempts=0;int states=0,stops=0;
    for(auto spec:{FixtureSpec{8,-1},FixtureSpec{9,1}})for(int mirrored=0;mirrored<2;++mirrored){
        const std::string name="d"+std::to_string(depth)+"_phase"+std::to_string(spec.phase)+"_north_tangent_"+
            (spec.direction>0?"east":"west")+(mirrored?"_mirror_south":"_original_north");
        const auto fixture=close_shore_fixture(m,spec.phase,1,spec.direction,name.c_str());const auto& src=m.starts.at(spec.phase);
        navchooser::World w{};navchooser::initialize(w,src,horizontal_place(fixture,src),yaw_offset(fixture,src),m.motor.kind,m.config);
        if(mirrored)reflect_initialized(w);
        while(!navchooser::ready(w)&&!w.fault){auto t=navchooser::advance(w,m.gait.data(),m.packed_motor.data(),larger_pond,4);attempts+=t.attempted_substeps;}
        while(!w.fault){int control=w.motor.navigation.motion.controls;int chosen=pick(w,actor,m.distant_feedback);
            auto it=expected.find({name,control});require(it!=expected.end(),"missing saved prefix");const auto& e=it->second;
            const double err=std::max({std::abs(w.pose.com_m.x-e.x),std::abs(w.pose.com_m.y-e.y),std::abs(w.pose.com_m.z-e.z)});
            require(err<1e-8 && chosen==e.action,"prefix mismatch");proof<<name<<','<<control<<','<<e.action<<','<<chosen<<','<<err<<'\n';
            if(control==120||control==160||control==200){
                const auto hold=tail::maneuver_room::forecast(w.motor,larger_pond);
                const auto dual=tail::dual_forecast::forecast(w.motor,larger_pond,false);
                const auto curved=tail::curved_bank::observe(w.motor,larger_pond);
                for(int a=0;a<15;++a) forecasts<<name<<','<<control<<','<<a<<','<<chosen<<','<<hold.valid<<','<<1000*hold.minimum_gap_m[a]<<','
                    <<dual.valid<<','<<1000*dual.held[a]<<','<<1000*dual.pulse[a]<<','<<curved.valid<<','<<curved.loss_s<<','<<1000*curved.min_gap_m<<'\n';
                cp::Writer s;s.value<uint32_t>(1);s.value(w);cp::write_atomic((out/(name+"-decision-"+std::to_string(control)+".bin")).u8string(),s.data);++states;
            }
            auto before=w.attempted_substeps;step(w,chosen,m);attempts+=w.attempted_substeps-before;
        }
        require(w.fault==navchooser::Clearance,"original stop mismatch");
        cp::Writer s;s.value<uint32_t>(1);s.value(w);cp::write_atomic((out/(name+"-stop.bin")).u8string(),s.data);++stops;
    }
    require(stops==4,"missing stops");std::ofstream manifest(out/"manifest.json");
    manifest<<"{\"schema\":1,\"depth_mm\":"<<depth<<",\"decision_states\":"<<states<<",\"stop_states\":"<<stops<<",\"attempted_substeps\":"<<attempts<<",\"optimizer_updates\":0,\"resets\":0}\n";return 0;
} catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 2;}}

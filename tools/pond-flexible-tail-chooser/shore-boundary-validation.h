// Held-out starts for the frozen chooser and motor. The seed changes placement only.
namespace shore_boundary {
constexpr uint32_t selection_seed=0x71EA2026u;
constexpr uint32_t maneuver_seed=0x6D4E126Bu;
constexpr uint32_t final_a=0xB03D2026u,final_b=0x2C6A2026u;
constexpr int floors[]={185,195,218,201};

void start_output(const fs::path& dir) {
    if(!fs::create_directory(dir)) throw std::runtime_error("Evidence directory must be unused");
    fs::create_directory(dir/"traces");
}

int hours(const Models& m,const fs::path& dir,int eligible_mask,Clock::time_point begin) {
    if(eligible_mask<1 || eligible_mask>15) throw std::runtime_error("Require one or more eligible swimmers");
    start_output(dir);
    const auto cells=reachable_cells(m.starts.front());
    std::vector<std::future<void>> jobs;
    for(int i=0;i<4;++i) if(eligible_mask & (1<<i)) {
        jobs.push_back(std::async(std::launch::async,[&,i] {
            std::ofstream out(dir/(std::string(endurance[i].name)+".csv"));
            out.exceptions(std::ios::failbit|std::ios::badbit);
            out<<"case,event,target_s,simulated_s,stage_pass,fault,accepted_substeps,attempted_substeps,unique_cells,"
                   "max_stall_controls,min_clearance_mm,mean_speed_mm_s,max_depth_error_mm,max_tilt_deg,reason\n";
            int next=1800;
            auto record=[&](const Case& c,int target,bool passed,const char* event,const std::string& reason) {
                const double measured=double(c.measured_windows)*motion_window_controls/controls_per_second;
                out<<std::setprecision(10)<<endurance[i].name<<','<<event<<','<<target<<','<<double(c.accepted)/samples_per_second
                   <<','<<passed<<','<<c.fault<<','<<c.accepted<<','<<c.attempted<<','<<c.visited.size()<<','
                   <<c.max_stall_controls<<','<<c.min_gap_m*1000<<','<<(measured?c.path_m*1000/measured:0.)<<','
                   <<c.max_depth_error_m*1000<<','<<c.max_tilt_deg<<','<<reason<<std::endl;
            };
            const auto checkpoint=[&](const Case& c) {
                if(c.complete_controls!=next*controls_per_second) return true;
                const bool pass=meets_motion_gates(c,next,floors[i]) && c.max_stall_controls<=407;
                record(c,next,pass,"stage",pass?"pass":"motion_coverage_or_stall");
                if(pass) next*=2;
                return pass;
            };
            const auto c=run_case(endurance[i],7200,floors[i],m,cells,dir,begin+std::chrono::seconds(280),
                                  checkpoint,false);
            if(c.outcome=="runtime_limit") throw std::runtime_error("Hour evaluation reached its deadline");
            if(c.fault && c.fault!=chooser::Clearance) throw std::runtime_error("Unexpected native fault during hour evaluation");
            if(c.fault) record(c,next,false,"stop",c.outcome);
        }));
    }
    for(auto& j:jobs) j.get();
    return 0;
}

int seeded(Models m,const fs::path& dir,uint32_t seed,Clock::time_point begin,bool screen=false,bool tangent=false,bool reserve_parallel=false,bool approach_pair=false) {
#ifdef CUDARL_SAMPLED_TEMPERATURE
    const bool selecting=true;
    if(!screen||tangent||m.starts.size()!=12||(seed!=0x74bd1121u&&seed!=0x74bd1122u))
        throw std::runtime_error("Invalid sampled development fixtures");
#else
    const bool selecting=seed==selection_seed || seed==maneuver_seed;
    if(m.starts.size()!=12 || (approach_pair ? (!screen || tangent || seed!=0x7512d30bu) :
        ((tangent?seed!=0x6c11261bu:(!selecting && seed!=final_a && seed!=final_b)) || (screen && seed!=maneuver_seed))))
        throw std::runtime_error("Unknown held-out seed or archive");
#endif
    const int depth=int(std::lround(-1000.*tail::snapshot(m.starts[8].motion.body).com_m.y));
    if(depth!=72 && depth!=75 && depth!=80) throw std::runtime_error("Unexpected depth");
    const float target=-.001f*depth;
    auto& rest=m.starts[0];
    const float dy=target-rest.legs[rest.active_leg].goal_m.y;
    rest.motion.body.position.y+=dy/physics::scale;
    for(auto& p:rest.motion.history) p.y+=dy;
    for(int i=0;i<rest.leg_count;++i) rest.legs[i].goal_m.y+=dy;
    tail::prepare_navigation(rest);
    start_output(dir);
    const auto cells=reachable_cells(m.starts.front());
    std::ofstream starts(dir/"starts.csv"),cases(dir/"cases.csv");
    for(auto* f:{&starts,&cases}) f->exceptions(std::ios::failbit|std::ios::badbit);
    starts<<"case,seed,depth_mm,phase,x_m,y_m,z_m,heading_deg,runway_mm,clearance_mm,speed_mm_s\n";
    cases<<"suite,depth_mm,case,seed,fault,pass,accepted_substeps,attempted_substeps,simulated_s,min_clearance_mm,"
           "max_stall_controls,close_s,unique_cells,cw_arc_deg,ccw_arc_deg,first_exit_s,max_depth_error_mm,max_tilt_deg"
#ifdef CUDARL_SHORE_PRACTICE
           ",longest_moving_near_s"
#endif
           "\n";
    constexpr const char* names[]={"approach_ccw","approach_cw","parallel_ccw","parallel_cw","inward_ccw","inward_cw","interior_rest","interior_moving"};
    const int count=approach_pair?2:(selecting?8:6);
    std::vector<tail::NavigationWorld> initial;
    struct Result {Case row;ShoreVisit visit;};
    std::vector<std::future<Result>> jobs;
    for(int i=0;i<count;++i) {
        if(reserve_parallel && (i==2 || i==3))continue;
        const auto draw=[&](int key){return cudarl::rng::uniform(seed,uint32_t(depth*16+i),key);};
        const int sign=(i%2)?-1:1;
        int phase=draw(0)<.5f?8:9;
        Start start{};
        float expected_gap=0,expected_runway=0;
        if(i<6) {
            const float azimuth=360.f*draw(1);
            const float x=std::cos(radians(azimuth)),z=std::sin(radians(azimuth));
            const float outward=float(std::atan2(-z/larger_pond.water_radius_z_m,x/larger_pond.water_radius_x_m)*180./tail::pi);
            if(tangent){
                const auto bed=cudarl::pond_geometry_v1::sample(larger_pond,.76*x*larger_pond.water_radius_x_m,.76*z*larger_pond.water_radius_z_m);
                const float local=float(std::atan2(bed.normal.z,-bed.normal.x)*180./tail::pi);
                expected_gap=8.f+4.f*float(i/2);
                start=place_shore_fixture(m,phase,x,z,local+sign*(84.f+12.f*draw(2)),.001*expected_gap,names[i],true);
            }else if(i<2) {
                expected_runway=125.f+60.f*draw(3);
                const float bearing=outward+sign*(15.f+30.f*draw(2));
                const moving_start_validation::MovingPlacement placement{names[i],azimuth,bearing-outward,expected_runway};
                start=moving_start_validation::place_moving(m,phase,x,z,bearing,placement);
            } else {
                const float bearing=outward+sign*(i<4?85.f+10.f*draw(2):108.f+25.f*draw(2));
                expected_gap=12.f+6.f*draw(3);
                start=place_shore_fixture(m,phase,x,z,bearing,.001*expected_gap,names[i]);
            }
        } else {
            phase=i==6?0:phase;
            start={names[i],size_t(phase),.65f*(draw(1)-.5f),.65f*(draw(2)-.5f),360.f*draw(3)};
        }
        const auto w=moving_start_validation::placed(m,start);
        if(seed==maneuver_seed) initial.push_back(w.motor.navigation);
        const double gap=1000.*(tangent?tail::shoreline_clearance_m(larger_pond,w.motor.navigation.motion.body,w.pose):tail::submerged_gap_m(larger_pond,w.motor.navigation.motion.body,w.pose));
        const double speed=1000.*physics::norm(horizontal(w.pose.com_velocity_m_s));
        const double runway=phase?1000.*moving_start_validation::horizontal_runway(w):0.;
        if(std::abs(w.pose.com_m.y-target)>.00001 || !(gap>0) || (phase?speed<6.:speed>.001) ||
           (expected_gap && std::abs(gap-expected_gap)>.015) || (expected_runway && std::abs(runway-expected_runway)>1.))
            throw std::runtime_error(std::string("Invalid seeded fixture geometry: ")+names[i]);
        starts<<std::setprecision(10)<<names[i]<<','<<seed<<','<<depth<<','<<phase<<','<<w.pose.com_m.x<<','<<w.pose.com_m.y<<','
              <<w.pose.com_m.z<<','<<start.heading_deg<<','<<runway<<','<<gap<<','<<speed<<'\n';
        jobs.push_back(std::async(std::launch::async,[&,start,i] {
            ShoreVisit visit;
            const int horizon=tangent?40:screen?120:(i<6?180:900);
#if defined(CUDARL_REQUEST_TRACE)
            const bool trace=screen;
#elif defined(CUDARL_TANGENT_TRACE)
            const bool trace=tangent;
#else
            const bool trace=false;
#endif
            const auto row=run_case(start,horizon,i<6?3:14,m,cells,dir,begin+std::chrono::seconds(90),
                                    {},trace,&visit);
            return Result{row,visit};
        }));
    }
    starts.close();
    if(!initial.empty()) {
        // This captures the already placed body and the live, extended request.
        cudarl::checkpoint::Writer writer;
        writer.array(initial);
        cudarl::checkpoint::write_atomic((dir/"initial-physical-states.bin").u8string(),writer.data);
    }
    size_t job=0;
    for(int i=0;i<count;++i) {
        if(reserve_parallel && (i==2 || i==3))continue;
        const auto result=jobs[job++].get();
        const auto& c=result.row;const auto& v=result.visit;
        if((c.fault && c.fault!=chooser::Clearance) || (!c.fault && c.accepted!=c.horizon_s*samples_per_second))
            throw std::runtime_error("Incomplete seeded evaluation or unexpected fault");
        cases<<std::setprecision(10)<<(tangent?"tangent":i<2?"approach":i<4?"parallel":i<6?"inward":"interior")<<','<<depth<<','<<names[i]<<','
             <<seed<<','<<c.fault<<','<<c.pass<<','<<c.accepted<<','<<c.attempted<<','<<double(c.accepted)/samples_per_second<<','
             <<c.min_gap_m*1000<<','<<c.max_stall_controls<<','<<double(c.perimeter_controls)/controls_per_second<<','
             <<c.visited.size()<<','<<v.cw_deg<<','<<v.ccw_deg<<','<<v.first_exit_s<<','<<c.max_depth_error_m*1000<<','<<c.max_tilt_deg
#ifdef CUDARL_SHORE_PRACTICE
             <<','<<double(v.longest_near_motion)/controls_per_second
#endif
             <<'\n';
    }
    return 0;
}
} // namespace shore_boundary

#define main archived_shore_evaluator_main
#include "../pond-flexible-tail-chooser/rate-evaluate.cpp"
#undef main

// Same fixture constructor, policy arithmetic and 4-control advances as the final evaluator.
namespace capture {
template<class T> void save(const fs::path& path,const T& state) {
    cudarl::checkpoint::Writer out;
    out.value<uint32_t>(1); out.value(state);
    cudarl::checkpoint::write_atomic(path.u8string(),out.data);
}
double bearing(V d) { return std::atan2(-d.z,d.x)*180./tail::pi; }
int run(int argc,char** argv) {
    if(argc!=10) throw std::runtime_error("GAIT MOTOR OWNER_ACTOR STARTS ARCHIVE_TRACES OUT OWNER DEPTH OTHER_ACTOR");
    const fs::path trace_dir=argv[5],output=argv[6];
    const std::string owner=argv[7];
    int alternate_mode=0;
    Models m;
    m.gait=tail::read_navigation_weights(argv[1],tail::NavigationMode::Gait);
    m.motor=tail::steering::read_model(argv[2]);
    m.config.study=tail::steering::Study::Rate; m.config.material=m.motor.material;
    m.packed_motor=m.motor.weights;
    m.packed_motor.insert(m.packed_motor.end(),m.motor.frozen_skip.begin(),m.motor.frozen_skip.end());
    m.starts=tail::read_navigation_worlds(argv[4]);
    cudarl::nn::CpuMlp<float> active(chooser::actor_spec()),other(chooser::actor_spec());
    active.params()=chooser::read_weights(argv[3],&m.distant_feedback);
    other.params()=chooser::read_weights(argv[9],&alternate_mode);
    if((owner=="parent"?2:4)!=m.distant_feedback || alternate_mode==m.distant_feedback)
        throw std::runtime_error("Wrong source controller");
    if(!fs::create_directory(output)) throw std::runtime_error("Output must be fresh");
    std::ofstream manifest(output/"captures.tsv"), decisions(output/"decisions.csv"),values(output/"scores.csv"),checks(output/"replay.csv");
    manifest<<"id\towner\tdepth_mm\tphase\tcontrol\tchosen\tfile\n";
    decisions<<std::setprecision(11)<<"id,previous_action,chosen,other_chosen,masked_chosen,previous_requested_mm_s,actual_mm_s,half_second_mm_s,request_bearing_deg,body_bearing_deg,COM_course_deg,instant_COM_course_deg,body_yaw_deg_s,COM_deg_s,curvature_rad_per_m,radius_mm,forecast_valid,half_second_reliable,current_clearance_mm\n";
    values<<std::setprecision(11)<<"id,action,source_logit,other_logit,masked_source_logit,source_probability,masked_source_probability,pred_min_gap_mm,pred_optimistic_gap_mm\n";
    checks<<"owner,depth_mm,phase,decision_count,coordinate_matches,max_COM_error_m,accepted_substeps,expected_final_s,terminal_fault\n";
    for(int phase:{8,9}){
        const int sign=phase==8?-1:1;
        const std::string name="phase"+std::to_string(phase)+"-bank1-direction"+std::to_string(sign);
        std::ifstream file(trace_dir/(name+".csv"));
        if(!file)throw std::runtime_error("Missing official original trace");
        std::map<int,close_probe::Expected> expect;
        std::string line;std::getline(file,line);
        double stop_s=-1;
        while(std::getline(file,line)){
            const auto fields=close_probe::fields(line);auto& e=expect[std::stoi(fields.at(0))];
            e.com={std::stof(fields[2]),std::stof(fields[3]),std::stof(fields[4])};
            if(fields.at(12)=="decision")e.action=std::stoi(fields.at(13));
            if(fields.at(12)=="stop")stop_s=std::stod(fields.at(1));
        }
        const auto fixture=close_shore_fixture(m,phase,1,sign,name.c_str());
        const auto& start=m.starts.at(phase);
        chooser::World w{};chooser::initialize(w,start,horizontal_place(fixture,start),yaw_offset(fixture,start),m.motor.kind,m.config);
        int control=0,samples=0,actions=0;
        float error=0;
        for(;;){
            if(auto row=expect.find(control);row!=expect.end()){
                error=std::max(error,float(physics::norm(w.pose.com_m-row->second.com)));++samples;
                if(error>1e-6)throw std::runtime_error("Replayed COM differs");
            }
            if(w.fault)break;
            if(chooser::ready(w)){
                const std::string key=owner+"-"+argv[8]+"-p"+std::to_string(phase)+"-c"+std::to_string(control);
                const fs::path path=output/("phase"+std::to_string(phase)+"-c"+std::to_string(control)+".bin");
                save(path,w);
                float obs[chooser::inputs]{},alt[chooser::inputs]{};
                chooser::observe(w,larger_pond,obs,m.distant_feedback);
                chooser::observe(w,larger_pond,alt,alternate_mode);
                active.forward(obs,1);other.forward(alt,1);
                std::array<float,15> logits{},masked{};
                std::copy_n(active.output(),15,logits.begin());
                std::fill(obs+35,obs+50,0.f);active.forward(obs,1);std::copy_n(active.output(),15,masked.begin());
                const int chosen=int(std::max_element(logits.begin(),logits.end())-logits.begin());
                const int masked_id=int(std::max_element(masked.begin(),masked.end())-masked.begin());
                const int other_id=int(std::max_element(other.output(),other.output()+15)-other.output());
                if(expect.at(control).action!=chosen)throw std::runtime_error("Decision differs from archive");
                const auto measure=tail::fast::feedback_sample(w.motor),before=tail::fast::feedback_sample(w.motor,25);
                const auto& body=w.motor.navigation.motion.body;const auto& request=w.motor.navigation.motion.request;
                const double rate=before.reliable&&measure.reliable?tail::yaw_offset_error(before.velocity_m_s,measure.velocity_m_s)/.5:0;
                const double v=physics::norm(horizontal(measure.velocity_m_s));
                const double undefined=std::numeric_limits<double>::quiet_NaN();
                const auto forecast=tail::maneuver_room::forecast(w.motor,larger_pond);
                decisions<<key<<','<<w.last_action<<','<<chosen<<','<<other_id<<','<<masked_id<<','<<w.config.target_speed_m_s*1000<<','<<physics::norm(horizontal(w.pose.com_velocity_m_s))*1000<<','<<v*1000<<','<<bearing(request.heading)<<','<<bearing(body.orientation.rotate({1,0,0}))<<','<<bearing(measure.velocity_m_s)<<','<<bearing(w.pose.com_velocity_m_s)<<','<<body.velocity[4]*180/tail::pi<<','<<(before.reliable&&measure.reliable?rate*180/tail::pi:undefined)<<','<<(before.reliable&&measure.reliable?rate/v:undefined)<<','<<(std::abs(rate)>1e-8?v*1000/std::abs(rate):undefined)<<','<<forecast.valid<<','<<measure.reliable<<','<<1000*tail::submerged_gap_m(larger_pond,body,w.pose)<<'\n';
                double denom=0,mask_denom=0;
                for(int a=0;a<15;++a){denom+=std::exp(logits[a]-logits[chosen]);mask_denom+=std::exp(masked[a]-masked[masked_id]);}
                for(int a=0;a<15;++a)values<<key<<','<<a<<','<<logits[a]<<','<<other.output()[a]<<','<<masked[a]<<','<<std::exp(logits[a]-logits[chosen])/denom<<','<<std::exp(masked[a]-masked[masked_id])/mask_denom<<','<<(forecast.valid?1000*forecast.minimum_gap_m[a]:undefined)<<','<<(forecast.valid?1000*forecast.optimistic_gap_m[a]:undefined)<<'\n';
                manifest<<key<<'\t'<<owner<<'\t'<<argv[8]<<'\t'<<phase<<'\t'<<control<<'\t'<<chosen<<'\t'<<fs::absolute(path).generic_string()<<'\n';
                if(!chooser::accept(w,chosen))throw std::runtime_error("Invalid source action");++actions;
            }
            const auto s=chooser::advance(w,m.gait.data(),m.packed_motor.data(),larger_pond,4);
            control+=s.controls;if(control>300)throw std::runtime_error("Missing fixed failure");
        }
        if(w.fault!=chooser::Clearance||w.accepted_substeps!=uint64_t(std::lround(800*stop_s)))throw std::runtime_error("Original failure time differs");
        save(output/("phase"+std::to_string(phase)+"-terminal-body.bin"),w.motor.navigation.motion.body);
        save(output/("phase"+std::to_string(phase)+"-terminal.bin"),w);
        checks<<owner<<','<<argv[8]<<','<<phase<<','<<actions<<','<<samples<<','<<error<<','<<w.accepted_substeps<<','<<stop_s<<','<<w.fault<<'\n';
    }return 0;
}
}
int main(int argc,char** argv){try{return capture::run(argc,argv);}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}

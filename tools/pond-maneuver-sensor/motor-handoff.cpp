#include "rl/flexible_tail_rate_chooser.h"
#include "habitat_config.h"
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>

namespace fs=std::filesystem;
namespace tail=cudarl::flexible_tail;
namespace rc=tail::rate_chooser;
namespace p=cudarl::physics;

constexpr float degrees=180.f/tail::pi;
float bearing(p::V v) {return atan2f(-v.z,v.x)*degrees;}
float speed(p::V v) {return hypotf(v.x,v.z)*1000.f;}
float delta(float a,float b) {return std::remainder(b-a,360.f);}
void check(bool ok,const char* message) {if(!ok)throw std::runtime_error(message);}

rc::World read_state(const fs::path& file) {
    const auto bytes=cudarl::checkpoint::read(file.string());
    cudarl::checkpoint::Reader reader{bytes};
    check(reader.value<uint32_t>()==1,"Unknown diagnostic state format");
    auto w=reader.value<rc::World>(); reader.finish();
    check(rc::ready(w)&&w.motor_kind==tail::steering::Kind::ProgramNonlinear,"Expected ready motor 88 world");
    return w;
}

// Inference-only observability control: same body phase, no sideslip or course error,
// vary only the incoming measured forward speed. This is not a simulation start.
void compare_aligned_speeds(std::ostream& out,const std::string& key,rc::World state,const std::vector<float>& packed) {
    auto& nav=state.motor.navigation;
    nav.motion.body.orientation=p::axis_rotation({0,1,0},0.f);
    nav.motion.request.heading={1,0,0};
    state.config.target_speed_m_s=.008f;
    state.config.desired_course_rate_rad_s=0.f;
    tail::BeatCourseSample sample{};
    sample.reliable=true;sample.fresh=true;
    float first[tail::navigation_inputs]{},base[3]{};
    for(float mm:{6.f,8.f,14.f}) {
        sample.velocity_m_s={mm*.001f,0,0};
        float obs[tail::navigation_inputs]{},means[3]{};
        tail::steering::observe_program(nav,state.motor.applied_offset,sample,state.config,obs);
        tail::steering::infer(state.motor_kind,packed.data(),packed.data()+563,obs,means);
        if(mm==6.f){std::copy_n(obs,tail::navigation_inputs,first);std::copy_n(means,3,base);}
        float input_delta=0.f,output_delta=0.f;
        for(int i=0;i<tail::navigation_inputs;++i) input_delta=std::max(input_delta,std::abs(obs[i]-first[i]));
        for(int i=0;i<3;++i) output_delta=std::max(output_delta,std::abs(means[i]-base[i]));
        out<<key<<','<<mm<<','<<input_delta<<','<<output_delta<<'\n';
    }
}

void record(std::ostream& out,const std::string& key,const rc::World& w,float t,int action,
            const std::vector<float>& packed,int attempted,int accepted) {
    const auto& nav=w.motor.navigation;
    const auto& body=nav.motion.body;
    const auto now=tail::fast::feedback_sample(w.motor),before=tail::fast::feedback_sample(w.motor,25);
    const float head=bearing(body.orientation.rotate({1,0,0})),target=bearing(nav.motion.request.heading);
    const float measured=bearing(now.velocity_m_s);
    const auto velocity=tail::turn_course(nav.motion,w.pose.com_m,tail::steering_history_controls)/.5f;
    float obs[tail::navigation_inputs]{},means[3]{};
    tail::fast::observe_program(w.motor,w.config,obs);
    tail::steering::infer(w.motor_kind,packed.data(),packed.data()+packed.size()-96,obs,means);
    const float omega=before.reliable&&now.reliable ? 2.f*tail::yaw_offset_error(before.velocity_m_s,now.velocity_m_s) : 0.f;
    out<<key<<','<<action<<','<<t<<','<<w.config.target_speed_m_s*1000.f<<','<<w.config.desired_course_rate_rad_s*degrees
       <<','<<target<<','<<head<<','<<bearing(w.pose.com_velocity_m_s)<<','<<measured<<','<<delta(measured,target)
       <<','<<speed(w.pose.com_velocity_m_s)<<','<<speed(velocity)<<','<<speed(now.velocity_m_s)
       <<','<<now.period_s<<','<<now.period_measured<<','<<omega*degrees<<','<<body.velocity[4]*degrees<<',';
    if(fabsf(omega)>1.e-6f)out<<speed(now.velocity_m_s)/fabsf(omega);
    out<<','<<w.pose.com_m.x<<','<<w.pose.com_m.z<<','<<w.pose.com_m.y<<','<<w.pose.tilt_deg
       <<','<<tail::submerged_gap_m(larger_pond,body,w.pose)*1000.<<','<<w.motor.applied_offset
       <<','<<means[0]<<','<<std::exp2(std::tanh(means[1]))<<','<<std::pow(1.5f,std::tanh(means[2]))
       <<','<<w.motor.targets[0]<<','<<body.angle[0]<<','<<body.angle[2]<<','<<attempted<<','<<accepted<<','<<w.fault<<'\n';
}

int main(int argc,char** argv) {
    try {
        if(argc!=4)throw std::runtime_error("Usage: motor_handoff_audit LIVE_DATA CAPTURE_ROOT NEW_OUTPUT");
        const fs::path data=argv[1],captures=argv[2],dir=argv[3];
        const auto gait=tail::read_navigation_weights((data/"fitted-gait.bin").string(),tail::NavigationMode::Gait);
        const auto model=tail::steering::read_model((data/"exploration-motor-88.bin").string());
        auto packed=model.weights;packed.insert(packed.end(),model.frozen_skip.begin(),model.frozen_skip.end());
        check(model.weights.size()==563&&model.frozen_skip.size()==96,"Unexpected motor dimensions");
        check(fs::create_directories(dir),"Must use fresh output directory");
        std::ofstream out(dir/"controls.csv");
        out.exceptions(std::ios::badbit|std::ios::failbit);
        std::ofstream outcomes(dir/"outcomes.csv");
        outcomes.exceptions(std::ios::badbit|std::ios::failbit);
        outcomes<<"actor,phase,decision_control,action,simulated_s,attempted_substeps,accepted_substeps,fault\n";
        std::ofstream senses(dir/"aligned-speed-observability.csv");
        senses.exceptions(std::ios::badbit|std::ios::failbit);
        senses<<"actor,phase,decision_control,measured_speed_mm_s,max_input_delta_vs_6,max_output_delta_vs_6\n";
        out<<std::setprecision(10)<<"actor,phase,decision_control,action,seconds,requested_speed_mm_s,requested_rate_deg_s,"
           "target_heading_deg,body_heading_deg,instant_COM_course_deg,beat_COM_course_deg,heading_error_deg,"
           "instant_speed_mm_s,half_s_speed_mm_s,beat_speed_mm_s,beat_period_s,period_measured,beat_course_rate_deg_s,"
           "body_yaw_rate_deg_s,beat_radius_mm,x_m,z_m,y_m,tilt_deg,accepted_pose_gap_mm,applied_yaw_trim,"
           "next_trim_latent,next_amplitude_scale,next_rate_phase_scale,applied_root_target,root_yaw_rad,passive_yaw_rad,"
           "attempted_substeps,accepted_substeps,fault\n";
        const auto started=std::chrono::steady_clock::now();
        uint64_t attempted=0,accepted=0;
        int forks=0;
        for(const std::string actor:{"parent","candidate"})for(int phase:{8,9})for(int ctrl:{40,160}) {
            const std::string prefix="phase"+std::to_string(phase)+"-c"+std::to_string(ctrl)+".bin";
            auto state=read_state(captures/(actor+"-80")/prefix);
            std::string key=actor+","+std::to_string(phase)+","+std::to_string(ctrl);
            compare_aligned_speeds(senses,key,state,packed);
            for(int speed_index=0;speed_index<3;++speed_index)for(int rate_index:{0,2,4}) {
                auto w=state;
                const int action=speed_index*5+rate_index;
                check(rc::accept(w,action),"Request rejected");
                record(out,key,w,0.f,action,packed,0,0);
                int run_accepted=0,run_attempted=0;
                // The normal player-facing motor computes fresh NN targets once per four controls.
                // Shortening this call to one control would change that physical trajectory.
                for(int i=0;i<50&&!w.fault;++i){
                    if(rc::ready(w))check(rc::accept(w,action),"Continuation rejected");
                    auto step=rc::advance(w,gait.data(),packed.data(),larger_pond,4);
                    run_attempted+=step.attempted_substeps;run_accepted+=step.accepted_substeps;
                    if(!w.fault)record(out,key,w,run_accepted/800.f,action,packed,run_attempted,run_accepted);
                }
                // A partial control can leave the body and accepted pose at different times.
                // End the motion series at its last complete sample and retain the precise stop clock.
                outcomes<<key<<','<<action<<','<<run_accepted/800.<<','<<run_attempted<<','<<run_accepted<<','<<w.fault<<'\n';
                attempted+=run_attempted;accepted+=run_accepted;++forks;
                check(std::chrono::steady_clock::now()-started<std::chrono::seconds(20),"20 s diagnostic cap");
            }
        }
        std::ofstream receipt(dir/"receipt.json");
        receipt<<"{\"forks\":"<<forks<<",\"max_simulated_seconds_per_fork\":4,\"attempted_substeps\":"<<attempted
            <<",\"accepted_substeps\":"<<accepted<<",\"wall_s\":"
            <<std::chrono::duration<double>(std::chrono::steady_clock::now()-started).count()
            <<",\"optimizer_updates\":0}\n";
    }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}

// Offline held-out transfer diagnostic. These fixed commands test a motor,
// not the chooser. A completed sequence is not a qualification pass.
#include "rl/flexible_tail_fast_steering.h"
#include "habitat_config.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <future>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace {
namespace tail = cudarl::flexible_tail;
namespace fast = tail::fast;
namespace phys = cudarl::physics;
using Clock = std::chrono::steady_clock;
constexpr float rad = tail::pi / 180.f;
constexpr int per_request = 10; // 10 motor decisions per 0.8 s chooser interval
static_assert(fast::decision_controls == 4 && tail::motor_control_s == .02f);

struct Case { int phase, sequence, sign, lag; };
struct Request { int intervals, speed, rate; };
using Schedule = std::array<Request, 5>;

Schedule schedule(Case c) {
    const int d = c.sign;
    if (c.sequence == 0)
        return {{{1,8,8*d},{2,6,0},{1,12,4*d},{2,8,-8*d},{3,6,0}}};
    if (c.sequence == 1)
        return {{{6,12,8*d},{3,8,0},{4,6,4*d},{5,12,-8*d},{5,8,0}}};
    return {{{8,12,8*d},{3,6,0},{2,8,4*d},{5,12,-8*d},{5,8,0}}};
}

// Collect per-leg extrema without resetting the world's cumulative counters.
struct Envelope {
    float origin;
    double gap = 1.e9, tilt = 0, depth = 0;
    double operator()(const cudarl::pond_geometry_v1::Parameters& pond,
                      const phys::BodyState& body, const tail::Snapshot& pose) {
        const double value = tail::NativeSubstepClearance{}(pond,body,pose);
        gap = std::min(gap, 1000.*value);
        tilt = std::max(tilt, double(pose.tilt_deg));
        depth = std::max(depth, 1000.*std::abs(pose.com_m.y-origin));
        return value;
    }
};
phys::V rotate(phys::V direction, float angle) {
    return phys::axis_rotation({0.f,1.f,0.f},angle*rad).rotate(direction);
}

std::string replay(Case c, const tail::NavigationWorld& initial, const std::vector<float>& gait,
                   const tail::steering::Model& model, Clock::time_point deadline) {
    fast::World w{};
    w.navigation = initial;
    auto& n = w.navigation;
    auto& motion = n.motion;
    if (motion.controls || n.leg_count < 1 || !phys::finite_body(motion.body))
        throw std::runtime_error("Bad moving start");
    w.pose = tail::snapshot(motion.body);
    for (int i=0; i<tail::motor_outputs; ++i) w.targets[i] = motion.last_targets[i];
    fast::set_feedback_mode(w,fast::FeedbackMode::PhaseAware);
    const auto incoming = fast::feedback_sample(w);
    if (!incoming.reliable) throw std::runtime_error("No moving course at entry");

    // As in rate-chooser playback, one continuous heading integrates each rate.
    // Only the requested bearing is initialized off course. No pose is rotated.
    const auto jobs = schedule(c);
    w.horizon_controls = 0;
    for (const auto& job:jobs) w.horizon_controls += job.intervals*per_request*fast::decision_controls;
    n.active_leg = 0;
    n.leg_count = 1;
    n.legs[0].choice = tail::Choice::TurnLeft; // rate mode, same choice for either sign
    n.legs[0].heading = rotate(incoming.velocity_m_s/phys::norm(incoming.velocity_m_s),float(c.lag));
    n.legs[0].end_control = w.horizon_controls;
    tail::prepare_navigation(n);
    tail::steering::Config config{};
    config.study = model.study;
    config.material = model.material;

    std::ostringstream out;
    out << std::setprecision(10);
    int planned = 0;
    for (size_t leg=0; leg<jobs.size(); ++leg) {
        const auto j = jobs[leg];
        const int steps = j.intervals*per_request;
        config.target_speed_m_s = j.speed/1000.f;
        config.desired_course_rate_rad_s = j.rate*rad;
        if (!tail::steering::valid_config(config)) throw std::runtime_error("Invalid request");
        Envelope env{motion.request.origin_m.y};
        const bool blocked = w.fault!=0;
        const auto substeps = w.accepted_substeps;
        double speed=0, mae=0, peak=0, lag=0, lastLag=0, progress=0;
        int samples=0, lagSamples=0, over20=0, noCourse=0;
        for (int t=0; t<steps&&!w.fault; ++t) {
            if (Clock::now()>=deadline) throw std::runtime_error("Transfer deadline");
            const auto before = w.pose.com_m;
            float x[tail::navigation_inputs],means[3];
            fast::observe_program(w,config,x);
            tail::steering::mean(model,x,means);
            const auto step = fast::advance_program(w,means,gait.data(),larger_pond,config,4,
                tail::IgnoreTurnSubstep{},[&](const auto& p,const auto& body,const auto& pose){
                    return env(p,body,pose);
                });
            if (fast::is_global_fault(step.fault)) throw std::runtime_error("Native failure");
            if (step.fault) break;
            if (step.controls!=4 || step.accepted_substeps!=64) throw std::runtime_error("Short advance");
            const auto heading = motion.request.heading;
            progress += 1000.*phys::dot(w.pose.com_m-before,rotate(heading,-.04f*j.rate));
            // A fixed 0.5 s horizontal COM window, fully within this leg.
            if ((t+1)*4 < 25) continue;
            const auto delta = tail::turn_course(motion,w.pose.com_m,25);
            const double v = 2000.*phys::norm(delta);
            ++samples; speed+=v; mae+=std::abs(v-j.speed); peak=std::max(peak,v); over20+=v>=20.;
            if (v<3.) { ++noCourse; continue; }
            lastLag = std::abs(tail::yaw_offset_error(delta,rotate(heading,-.25f*j.rate))/rad);
            ++lagSamples; lag+=lastLag;
        }
        out << c.phase << ',' << c.sequence << ',' << c.sign << ',' << c.lag << ',' << leg
            << ',' << planned*.08 << ',' << steps*.08 << ',' << (w.accepted_substeps-substeps)*.00125
            << ',' << j.speed << ',' << j.rate << ',' << (blocked?"blocked":w.fault?"stopped":"complete")
            << ',' << w.fault << ',' << samples << ',' << over20 << ',' << noCourse << ',';
        if (samples) out << speed/samples << ',' << mae/samples << ',' << peak;
        else out << ",,";
        out << ',';
        if (lagSamples) out << lag/lagSamples << ',' << lastLag;
        else out << ',';
        out << ',';
        if (!blocked) out << progress << ',' << env.gap << ',' << env.tilt << ',' << env.depth;
        else out << ",,,";
        out << '\n';
        planned+=steps;
    }
    if (!w.fault && (motion.controls!=w.horizon_controls || !w.truncated))
        throw std::runtime_error("Incomplete sequence");
    return out.str();
}
} // namespace

int main(int argc,char** argv) try {
    if (argc!=5 || std::filesystem::exists(argv[4]))
        throw std::runtime_error("Expected gait actor held-out-turn-starts new-csv");
    const auto gait = tail::read_navigation_weights(argv[1],tail::NavigationMode::Gait);
    const auto model = tail::steering::read_model(argv[2]);
    const auto starts = tail::read_navigation_worlds(argv[3]);
    if (starts.size()<3 || (model.kind!=tail::steering::Kind::ProgramNonlinear && model.kind!=tail::steering::Kind::Split) ||
        model.material!=tail::Material::Baseline) throw std::runtime_error("Unexpected motor or fixtures");
    const auto deadline = Clock::now()+std::chrono::seconds(17);
    std::vector<std::future<std::string>> tasks;
    constexpr int angles[]{0,0,-103,103,-159,159};
    for(int phase=0;phase<2;++phase)for(int k=0;k<6;++k)for(int sign:{-1,1}){
        Case c{phase,k,sign,angles[k]};
        tasks.push_back(std::async(std::launch::async,[&,c]{
            return replay(c,starts.at(c.phase*2),gait,model,deadline);
        }));
    }
    std::ostringstream content;
    for(auto& job:tasks)content << job.get();
    std::ofstream f(argv[4]);
    f.exceptions(std::ios::failbit|std::ios::badbit);
    f << "phase,sequence,sign,initial_lag_deg,leg,start_s,planned_s,accepted_s,request_mm_s,rate_deg_s,status,"
         "fault,samples,over20,below3,mean_speed,speed_mae,peak_speed,mean_abs_lag_deg,last_abs_lag_deg,"
         "progress_mm,min_gap_mm,tilt_deg,depth_error_mm\n" << content.str();
    std::cout << "Diagnostic only: 24 sequences, 120 scheduled requests. No qualification or training.\n";
    return 0;
} catch(const std::exception& e){ std::cerr << e.what() << '\n';return 1;}

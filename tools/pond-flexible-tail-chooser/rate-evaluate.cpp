#include "habitat_config.h"
#include "nn/mlp_cpu.h"
#ifdef CUDARL_SPLIT_EVAL
#include "split-chooser.h"
#endif
#ifdef CUDARL_SAMPLED_TEMPERATURE
#include "rl/ppo_math.h"
#endif
#include "rl/flexible_tail_rate_chooser.h"
#ifdef CUDARL_REQUEST_DURATION
#include "request-duration.h"
#endif
#include "rl/flexible_tail_shore_boundary.h"
#include "rl/flexible_tail_chooser_checkpoint.h"
#ifdef CUDARL_TANGENT_FORK
#include "region_credit.h"
#endif

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <future>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {
namespace tail = cudarl::flexible_tail;
namespace chooser = tail::rate_chooser;
namespace legacy = tail::chooser;
namespace physics = cudarl::physics;
namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;
using physics::V;
using Cell = std::pair<int, int>;

constexpr int diagnostic_seconds = 120;
constexpr int endurance_seconds = 300;
constexpr int controls_per_second = 50;
constexpr int samples_per_second = controls_per_second * tail::turn_substeps_per_control;
constexpr int motion_window_controls = controls_per_second / 2;
constexpr int runtime_limit_s = 30;
constexpr float cell_size_m = .05f;
constexpr float visit_displacement_m = .006f;
constexpr float speed_floor_m_s = .006f;
constexpr float shallow_gap_m = .020f;

static_assert(tail::motor_control_s == .02f);
static_assert(samples_per_second == 800);

struct Start {
    const char* name;
    size_t archived_row;
    float x_radius, z_radius;
    float heading_deg;
    bool exact_godot = false;
};

// Normalized starts use the current water radii and archived pose/phase.
// Heading is absolute world yaw from +X. Each row starts one fresh case.
constexpr std::array<Start, 12> diagnostic{{
    {"godot_rest", 0, 0, 0, 0, true},
    {"center_west", 9, -.05f, .01f, 174.f},
    {"center_north", 1, .03f, -.03f, 90.f},
    {"center_south", 8, -.02f, -.07f, -90.f},
    {"east_shelf_tangent", 10, .43f, .09f, 65.f},
    {"west_shelf_tangent", 11, -.41f, -.13f, -113.f},
    {"north_shelf_tangent", 5, .10f, -.42f, 154.f},
    {"south_shelf_tangent", 4, -.07f, .44f, -19.f},
    {"northeast_to_center", 3, .28f, -.27f, -137.f},
    {"southwest_to_center", 2, -.27f, .29f, 45.f},
    {"northwest_diagonal", 8, -.25f, -.24f, 123.f},
    {"southeast_diagonal", 9, .24f, .25f, -57.f}
}};
constexpr std::array<Start, 4> endurance{{
    {"endurance_godot_rest", 0, 0, 0, 0, true},
    {"endurance_northeast", 11, .20f, -.36f, 23.f},
    {"endurance_west", 6, -.35f, -.06f, 128.f},
    {"endurance_southwest", 7, -.16f, .29f, -78.f}
}};
constexpr int substep_cap =
    (diagnostic.size() * diagnostic_seconds + endurance.size() * endurance_seconds) * samples_per_second;
static_assert(substep_cap == 2112000);

struct Models {
#ifdef CUDARL_SPLIT_EVAL
    cudarl::split::Model split_policy;
#endif
#ifdef CUDARL_SAMPLED_TEMPERATURE
    float inverse_temperature=1.f;
    uint32_t sampling_seed=0;
#endif
#ifdef CUDARL_REQUEST_DURATION
    std::vector<float> duration_weights;
#endif
#ifdef CUDARL_TANGENT_FORK
    std::vector<float> fork_critic;
#endif
    std::vector<float> gait, packed_motor, policy;
    tail::steering::Model motor;
    tail::steering::Config config;
    bool old_loader_rejected = false;
    bool audit_shore_reward = false;
    int distant_feedback = 0;
    std::vector<tail::NavigationWorld> starts;



};

struct CellVisit {
    int first_entry = -1, first_credit = -1, longest_stay = 0, entries = 0;
};

struct Case {
    Start start;
    int horizon_s;
    int attempted = 0, accepted = 0, fault = 0;
    int decisions = 0, left = 0, right = 0, keep = 0;
    int repeats = 0, perimeter_controls = 0, complete_controls = 0, measured_windows = 0;
    int current_stall_controls = 0, max_stall_controls = 0;
    double path_m = 0, min_gap_m = std::numeric_limits<double>::infinity();
    double requested_speed_sum_m_s = 0, actual_speed_sum_m_s = 0, perimeter_angle_rad = 0;
    int speed_samples = 0;
    float max_tilt_deg = 0, max_depth_error_m = 0;
    std::set<Cell> visited;
    std::set<Cell> outside_reference;
    std::map<Cell,CellVisit> coverage_detail;
    std::string outcome;
    bool pass = false;
};

float radians(float deg) { return deg * (tail::pi / 180.f); }

V horizontal(V position) {
    position.y = 0.f;
    return position;
}

Cell cell_at(V position) {
    return {static_cast<int>(std::floor(position.x / cell_size_m + .5f)),
        static_cast<int>(std::floor(position.z / cell_size_m + .5f))};
}

V horizontal_place(const Start& start, const tail::NavigationWorld& archived) {
    if (start.exact_godot) return horizontal(tail::snapshot(archived.motion.body).com_m);
    return {start.x_radius * float(larger_pond.water_radius_x_m), 0.f,
        start.z_radius * float(larger_pond.water_radius_z_m)};
}

float yaw_offset(const Start& start, const tail::NavigationWorld& archived) {
    if (start.exact_godot) return 0.f;
    const V aim = physics::axis_rotation({0.f, 1.f, 0.f}, radians(start.heading_deg)).rotate({1.f, 0.f, 0.f});
    const V incoming = archived.legs[archived.active_leg].heading;
    return std::atan2(physics::cross(incoming, aim).y, physics::dot(incoming, aim));
}

std::set<Cell> reachable_cells(const tail::NavigationWorld& reference) {
    const int radius_x = static_cast<int>(std::ceil(larger_pond.water_radius_x_m / cell_size_m));
    const int radius_z = static_cast<int>(std::ceil(larger_pond.water_radius_z_m / cell_size_m));
    std::set<Cell> reachable;
    for (int x = -radius_x; x <= radius_x; ++x) {
        for (int z = -radius_z; z <= radius_z; ++z) {
            for (int direction = 0; direction < 8; ++direction) {
                legacy::World state{};
                legacy::initialize(state, reference, {x * cell_size_m, 0.f, z * cell_size_m},
                    radians(45.f * direction));
                if (tail::submerged_gap_m(larger_pond, state.navigation.motion.body, state.pose) > 0.) {
                    reachable.emplace(x, z);
                    break;
                }
            }
        }
    }
    if (reachable.empty()) throw std::runtime_error("No certifiable upright coverage cells");
    return reachable;
}

void write_number(std::ostream& out, double value) {
    if (std::isfinite(value)) out << value;
}

struct VisitTracker {
    Cell cell{};
    V entry{};
    int entry_control = 0;
    bool credited = false;

    void record(Case& row, const std::set<Cell>& reachable, V com, int control) {
        const auto current = cell_at(com);
        if (current != cell) {
            cell = current;
            entry = com;
            entry_control = control;
            credited = false;
        }
        // Keep exact cell crossings separate from the unmodified visit gate.
        CellVisit* detail = nullptr;
        if (row.horizon_s == 1800) {
            detail = &row.coverage_detail[cell];
            if (detail->first_entry < 0) detail->first_entry = entry_control;
            if (control == entry_control || (entry_control == 0 && control == 1)) ++detail->entries;
            detail->longest_stay = std::max(detail->longest_stay,control-entry_control);
        }
        if (credited || control - entry_control < controls_per_second ||
            physics::norm(horizontal(com - entry)) < visit_displacement_m) return;
        credited = true;
        if (detail && detail->first_credit < 0) detail->first_credit = control;
        if (reachable.count(cell)) {
            if (!row.visited.insert(cell).second) ++row.repeats;
        } else {
            row.outside_reference.insert(cell);
        }
    }
};

bool meets_motion_gates(const Case& row,int horizon_s,int cell_floor) {
    const double measured_s=double(row.measured_windows)*motion_window_controls/controls_per_second;
    return row.complete_controls==horizon_s*controls_per_second && row.accepted==horizon_s*samples_per_second &&
        row.fault==0 && row.min_gap_m>0 && row.max_tilt_deg<=10.f && row.max_depth_error_m<=.001f &&
        measured_s>0 && row.path_m/measured_s>=speed_floor_m_s && int(row.visited.size())>=cell_floor &&
        row.left+row.right>=2;
}

using HorizonCheck = std::function<bool(const Case&)>;
struct ShoreVisit {
    bool near=false,visited=false;
    double last=0,angle=0,low=0,high=0,cw_deg=0,ccw_deg=0,first_exit_s=-1;
    int exit_controls=0,near_motion_controls=0,longest_near_motion=0;
    void observe(V com,double gap,double rolling,int controls,int elapsed) {
        const double bearing=std::atan2(double(com.z),double(com.x));
        if(gap>0 && gap<=shallow_gap_m) {
            if(near) angle+=std::remainder(bearing-last,2.*tail::pi);
            else angle=low=high=0;
            low=std::min(low,angle);
            high=std::max(high,angle);
            cw_deg=std::max(cw_deg,(angle-low)*180./tail::pi);
            ccw_deg=std::max(ccw_deg,(high-angle)*180./tail::pi);
            near=visited=true;
        } else near=false;
        near_motion_controls=near && rolling>=speed_floor_m_s ? near_motion_controls+controls : 0;
        longest_near_motion=std::max(longest_near_motion,near_motion_controls);
        last=bearing;
        exit_controls=visited && gap>=.030 && rolling>=speed_floor_m_s ? exit_controls+controls : 0;
        if(exit_controls>=2*controls_per_second && first_exit_s<0) first_exit_s=double(elapsed)/controls_per_second;
    }
};
#ifdef CUDARL_CAPTURE_SHORE_DECISIONS
#include "../pond-shoreline-diagnosis/capture_hook.h"
#endif
#ifdef CUDARL_OFFLINE_SHORE_WITNESS
#include "../pond-shoreline-diagnosis/witness_hook.h"
#endif
#ifdef CUDARL_TANGENT_FORK
#include "tangent-release-forks.h"
#endif
Case run_case(Start start, int horizon_s, int cell_floor, const Models& models,
              const std::set<Cell>& reachable, const fs::path& output, Clock::time_point deadline,
              const HorizonCheck& horizon_check = {},bool trace_enabled=true,ShoreVisit* visit=nullptr) {
    Case row{start, horizon_s};
#ifdef CUDARL_OFFLINE_SHORE_WITNESS
    if (!witness::active) {
        witness::verify_branches(output,start.name,[&](ShoreVisit& shore){
            return run_case(start,horizon_s,cell_floor,models,reachable,output,deadline,{},false,&shore);
        });
    }
#endif
#ifdef CUDARL_CAPTURE_SHORE_DECISIONS
    const ShoreCapture capture(output,start.name);
#endif
    std::ostringstream trace;
#ifdef CUDARL_REQUEST_TRACE
    // Offline first-divergence test. Resolve the recorded case/control once.
    int fork_control=-1,expected_choice=-1,substitute=-1;
    std::ifstream swaps(output.parent_path()/"one-choice.txt");
    std::string name;int at,before,after;
    while(swaps>>name>>at>>before>>after)if(name==start.name){
        if(fork_control!=-1||at<0||before<0||before>=chooser::actions||after<0||after>=chooser::actions)
            throw std::runtime_error("Invalid single-request replay");
        fork_control=at;expected_choice=before;substitute=after;
    }
#endif
    trace << std::setprecision(9)
          << "control,time_s,x_m,y_m,z_m,heading_x,heading_z,rolling_speed_mm_s,clearance_bound_mm,"
          << "tilt_deg,depth_error_mm,unique_cells,event,action,requested_speed_mm_s,actual_COM_speed_mm_s,"
          << "requested_course_rate_deg_s";
    for (int action = 0; action < chooser::actions; ++action) trace << ",logit" << action;
#ifdef CUDARL_REQUEST_DURATION
    trace << ",issued_ticks,remaining_ticks";
    int issued_ticks=0;
    tail::request_duration::ClockState commitment{};
    cudarl::nn::CpuMlp<float> duration(tail::request_duration::spec(3));
    if(!models.duration_weights.empty()) duration.params()=models.duration_weights;
#endif
    trace << ",fault\n";
#ifdef CUDARL_SPLIT_EVAL
    cudarl::split::CpuActor actor(models.split_policy);
#else
    cudarl::nn::CpuMlp<float> actor(chooser::actor_spec());
    actor.params() = models.policy;
#endif
    std::ofstream risks;
    if (models.audit_shore_reward) {
        risks.exceptions(std::ios::failbit | std::ios::badbit);
        risks.open(output / (std::string(start.name) + "-risk.csv"));
        risks << std::setprecision(10) << "control,time_s,gap_mm,beat_speed_mm_s,estimate,new_loss_s,old_cost_per_s,new_cost_per_s\n";
    }
    const auto& archived = models.starts.at(start.archived_row);
    chooser::World world{};
    chooser::initialize(world, archived, horizontal_place(start, archived), yaw_offset(start, archived),
        models.motor.kind, models.config);
    const float depth_y = archived.legs[archived.active_leg].goal_m.y;
    const auto measured_gap = [&]() {
        // The near-bank and return-to-open-water checks use 20 and 30 mm.
        // Fixture placement, the reference coverage map and learned inputs
        // retain their original definitions for the paired replay.
        const auto& body=world.motor.navigation.motion.body;
        return tail::shoreline_clearance_m(larger_pond,body,world.pose);
    };
    const auto speed = [&]() {
        return physics::norm(tail::turn_course(world.motor.navigation.motion, world.pose.com_m,
            tail::steering_history_controls)) / (tail::steering_history_controls * tail::motor_control_s);
    };
    const auto log = [&](const char* event, int action = -1, const float* logits = nullptr) {
        if (!trace_enabled) return;
        const auto heading = world.motor.navigation.motion.request.heading;
        const auto com = world.pose.com_m;
        trace << row.complete_controls << ',' << double(row.accepted) / samples_per_second << ','
              << com.x << ',' << com.y << ',' << com.z << ',' << heading.x << ',' << heading.z << ',';
        write_number(trace, 1000. * speed());
        trace << ',';
        write_number(trace, 1000. * measured_gap());
        trace << ',' << world.pose.tilt_deg << ',' << 1000.f * std::abs(depth_y - com.y) << ','
              << row.visited.size() << ',' << event << ',';
        if (action >= 0) trace << action;
        trace << ',' << 1000.f * world.config.target_speed_m_s << ','
            << 1000.f * physics::norm(world.pose.com_velocity_m_s) << ','
            << world.config.desired_course_rate_rad_s * (180.f / tail::pi);
        for (int i = 0; i < chooser::actions; ++i) {
            trace << ',';
            if (logits) write_number(trace, logits[i]);
        }
#ifdef CUDARL_REQUEST_DURATION
        trace << ',' << (logits?issued_ticks:0) << ',' << commitment.remaining;
#endif
        trace << ',' << row.fault << '\n';
    };
    row.min_gap_m = measured_gap();
    row.max_tilt_deg = world.pose.tilt_deg;
    row.max_depth_error_m = std::abs(depth_y - world.pose.com_m.y);
    if (!(row.min_gap_m > 0.)) {
        row.fault = 2;
        row.outcome = "initial_clearance";
        log("stop");
        std::ofstream file(output / "traces" / (std::string(start.name) + ".csv")); file << trace.str();
        return row;
    }
    log("start");
    if(visit) visit->observe(world.pose.com_m,row.min_gap_m,speed(),0,0);

    constexpr int warmup_controls = 6 * controls_per_second;
    const int limit_control = horizon_s * controls_per_second;
    VisitTracker coverage{cell_at(world.pose.com_m), world.pose.com_m};
    V motion_window_start = world.pose.com_m;
    int last_motion_window_control = 0;
    float last_bearing = std::atan2(world.pose.com_m.z, world.pose.com_m.x);
    const auto historical_com = [&](int control) {
        const auto& motion = world.motor.navigation.motion;
        if(control == motion.controls) return world.pose.com_m;
        const int back = motion.controls - control;
        if(back < 1 || back > tail::turn_history_controls) throw std::runtime_error("Missing exact COM history endpoint");
        return motion.history[(motion.history_next + tail::turn_history_controls - back) % tail::turn_history_controls];
    };
    while (row.complete_controls < limit_control) {
        if (Clock::now() >= deadline) {
            row.outcome = "runtime_limit";
            break;
        }
        if (chooser::ready(world)) {
            float input[chooser::inputs];
            chooser::observe(world, larger_pond, input, models.distant_feedback);
            if (models.audit_shore_reward) {
                const auto risk = tail::shore_boundary::observe(world.motor, larger_pond);
                const float remaining = input[tail::bank::ConstantTransportTime] * tail::bank::time_scale_s;
                const float old_cost = input[tail::bank::TransportTimeValid] > 0
                    ? .10f * physics::clamp(1.f - remaining / 12.f, 0.f, 1.f) : 0.f;
                risks << row.complete_controls << ',' << row.complete_controls * double(tail::motor_control_s) << ','
                      << 1000 * tail::submerged_gap_m(larger_pond, world.motor.navigation.motion.body, world.pose) << ','
                      << 1000 * physics::norm(tail::fast::feedback_sample(world.motor).velocity_m_s) << ','
                      << static_cast<int>(risk.estimate) << ',' << risk.seconds_to_loss << ',' << old_cost << ','
                      << risk.cost_per_second() << '\n';
            }
            actor.forward(input, 1);
            const float* logits = actor.output();
            if (!std::all_of(logits, logits + chooser::actions, physics::finite_number)) {
                row.fault = 3;
                row.outcome = "invalid_actor_output";
                break;
            }
            int choice = static_cast<int>(std::max_element(logits, logits + chooser::actions) - logits);
#ifdef CUDARL_SAMPLED_TEMPERATURE
            uint32_t key=uint32_t(std::lround(-1000.*depth_y));
            for(const char* c=start.name;*c;++c)key=key*31u+uint32_t(*c);
            float scaled[chooser::actions],logp[chooser::actions];
            for(int a=0;a<chooser::actions;++a)scaled[a]=logits[a]*models.inverse_temperature;
            cudarl::rl::log_softmax(scaled,chooser::actions,logp);
            choice=cudarl::rl::sample_action(logp,chooser::actions,
                cudarl::rng::uniform(models.sampling_seed,key,row.decisions),false);
#endif
#ifdef CUDARL_REQUEST_DURATION
            int length=0;
            if(!commitment.remaining && !models.duration_weights.empty()){
                float features[tail::request_duration::inputs];
                tail::request_duration::features(input,choice,0,features);
                duration.forward(features,1);
                if(!std::all_of(duration.output(),duration.output()+3,physics::finite_number))
                    throw std::runtime_error("Nonfinite duration logits");
                length=int(std::max_element(duration.output(),duration.output()+3)-duration.output());
            }
            issued_ticks=commitment.remaining?0:tail::request_duration::ticks(length);
            choice=tail::request_duration::dispatch(commitment,choice,length);
#endif
#ifdef CUDARL_TANGENT_FORK
            if (!models.fork_critic.empty() && row.complete_controls==120 &&
                (std::string(start.name)=="parallel_cw" || std::string(start.name)=="parallel_ccw"))
                tangent_release::compare(world,choice,models,output,start.name,deadline);
#endif
#ifdef CUDARL_OFFLINE_SHORE_WITNESS
            if(witness::active)choice=witness::active->intervene(world,row.complete_controls,choice,row.current_stall_controls);
#endif
#ifdef CUDARL_CAPTURE_SHORE_DECISIONS
            capture.decision(world,row.complete_controls,choice);
#endif
#ifdef CUDARL_REQUEST_TRACE
            if(row.complete_controls==fork_control){
                if(choice!=expected_choice)throw std::runtime_error("First-divergence replay mismatch");
                choice=substitute;
            }
#endif
            if (!chooser::accept(world, choice)) {
                row.fault = world.fault ? world.fault : 6;
                row.outcome = "invalid_action";
                break;
            }
            ++row.decisions;
            if (chooser::action_rate_deg_s(choice) == 0) ++row.keep;
            if (chooser::action_rate_deg_s(choice) > 0) ++row.left;
            if (chooser::action_rate_deg_s(choice) < 0) ++row.right;
            log("decision", choice, logits);
        }
        const int previous_control = row.complete_controls;
        const int requested_controls = std::min(4, limit_control - row.complete_controls);
        const auto step = chooser::advance(world, models.gait.data(), models.packed_motor.data(), larger_pond, requested_controls);
        row.attempted += step.attempted_substeps;
        row.accepted += step.accepted_substeps;
        row.min_gap_m = std::min(row.min_gap_m, double(world.min_gap_m));
        row.max_tilt_deg = std::max(row.max_tilt_deg, world.peak_tilt_deg);
        row.max_depth_error_m = std::max(row.max_depth_error_m, world.peak_depth_error_m);
        row.complete_controls += step.controls;
        if (step.fault != 0 || step.controls != requested_controls) {
#ifdef CUDARL_CAPTURE_SHORE_DECISIONS
            capture.save(world,"stop");
#endif
            row.fault = step.fault ? step.fault : 6;
            row.outcome = "native_stop";
            break;
        }
        const auto com = world.pose.com_m;
        // Recover the exact original 20 ms coverage and half-second speed
        // endpoints from native history without altering 80 ms motor decisions.
        for(int control=previous_control+1;control<=row.complete_controls;++control)
            coverage.record(row, reachable, historical_com(control), control);
        if (measured_gap() <= shallow_gap_m) {
            row.perimeter_controls += step.controls;
            const float bearing = std::atan2(com.z, com.x);
            row.perimeter_angle_rad += std::remainder(double(bearing-last_bearing), 2.*tail::pi);
        }
        last_bearing=std::atan2(com.z,com.x);
        while(last_motion_window_control+motion_window_controls<=row.complete_controls) {
            last_motion_window_control += motion_window_controls;
            const auto endpoint = historical_com(last_motion_window_control);
            if (last_motion_window_control > warmup_controls) {
                row.path_m += physics::norm(horizontal(endpoint - motion_window_start));
                ++row.measured_windows;
            }
            motion_window_start = endpoint;
        }
        if (row.complete_controls > warmup_controls) {
            for(int control=std::max(previous_control+1,warmup_controls+1);control<=row.complete_controls;++control){
                const auto then=historical_com(control),before=historical_com(control-motion_window_controls);
                const float rolling=physics::norm(horizontal(then-before)) / .5f;
                row.current_stall_controls=rolling<speed_floor_m_s?row.current_stall_controls+1:0;
#ifdef CUDARL_OFFLINE_SHORE_WITNESS
                if(witness::active && row.current_stall_controls==408 && !witness::active->first_disqualified_control)
                    witness::active->first_disqualified_control=control;
#endif
#ifdef CUDARL_CAPTURE_SHORE_DECISIONS
                capture.stall_crossed(control,row.current_stall_controls);
#endif
                row.max_stall_controls=std::max(row.max_stall_controls,row.current_stall_controls);
            }
        }
        row.requested_speed_sum_m_s += world.config.target_speed_m_s;
        row.actual_speed_sum_m_s += physics::norm(world.pose.com_velocity_m_s);
        ++row.speed_samples;
        if(visit) visit->observe(com,measured_gap(),
                                 speed(),step.controls,row.complete_controls);
        log("macro");
        if(horizon_check && row.complete_controls%(1800*controls_per_second)==0 && !horizon_check(row)) {
            row.outcome="stage_gate";
            break;
        }
    }
    row.pass = meets_motion_gates(row,horizon_s,cell_floor);
    if (row.outcome.empty()) row.outcome = row.pass ? "pass" : "metrics";
    log(row.pass ? "pass" : "stop");
    if(trace_enabled){std::ofstream file(output / "traces" / (std::string(start.name) + ".csv"));
        file.exceptions(std::ios::failbit | std::ios::badbit); file << trace.str();}
    return row;
}

template <size_t N>
std::vector<Case> run_parallel(const std::array<Start, N>& starts, int horizon_s, int cells,
                               const Models& models, const std::set<Cell>& reachable,
                               const fs::path& output, Clock::time_point deadline) {
    std::vector<std::future<Case>> futures;
    futures.reserve(N);
    for (auto start : starts) {
        futures.push_back(std::async(std::launch::async, [&, start] {
            return run_case(start, horizon_s, cells, models, reachable, output, deadline);
        }));
    }
    std::vector<Case> results;
    results.reserve(N);
    for (auto& future : futures) results.push_back(future.get());
    return results;
}

template <size_t N>
void write_starts(std::ostream& out, const char* stage, const std::array<Start, N>& starts,
                  const Models& models) {
    for (const auto& start : starts) {
        const auto& archived = models.starts.at(start.archived_row);
        const auto com = horizontal_place(start, archived);
        out << stage << ',' << start.name << ',' << start.archived_row << ','
            << com.x << ',' << tail::snapshot(archived.motion.body).com_m.y << ',' << com.z << ','
            << yaw_offset(start, archived) << ',' << start.exact_godot << '\n';
    }
}

int evaluate(const Models& models, const fs::path& output, Clock::time_point begin) {
    const auto deadline = begin + std::chrono::seconds(runtime_limit_s);
    if (models.starts.size() != 12 || !fs::create_directory(output))
        throw std::runtime_error("Expected the 12 archived straight starts and a new output directory");
    fs::create_directory(output / "traces");
    {
        chooser::World sensory{};const auto& archived=models.starts.front();
        chooser::initialize(sensory,archived,horizontal_place(diagnostic.front(),archived),0.f,models.motor.kind,models.config);
        const auto before=sensory.motor.navigation.motion.body;
        float observation[chooser::inputs];chooser::observe(sensory,larger_pond,observation,models.distant_feedback);
        if(std::memcmp(&before,&sensory.motor.navigation.motion.body,sizeof(before)))throw std::runtime_error("Sensory query changed native body");
        for(float value:observation)if(!physics::finite_number(value))throw std::runtime_error("Nonfinite chooser sensory input");
#ifdef CUDARL_SPLIT_EVAL
        cudarl::split::CpuActor actor(models.split_policy);
#else
        cudarl::nn::CpuMlp<float> actor(chooser::actor_spec());actor.params()=models.policy;
#endif
        actor.forward(observation,1);
        for(int action=0;action<chooser::actions;++action)if(!physics::finite_number(actor.output()[action]))throw std::runtime_error("Invalid nine-action chooser inference");
        std::ofstream metadata(output/"metadata-check.json");
        metadata<<"{\"pass\":true,\"physics_steps\":0,\"optimizer_updates\":0,\"sensory_did_not_change_body\":true,\"old_chooser_loader_rejected\":"
            <<(models.old_loader_rejected?"true":"false")<<",\"chooser_schema\":"<<chooser::schema<<",\"chooser_inputs\":"<<chooser::inputs
            <<",\"chooser_actions\":"<<chooser::actions<<",\"distant_feedback\":"<<(models.distant_feedback?"true":"false")<<",\"decision_controls\":"<<chooser::decision_controls
            <<",\"motor_kind\":"<<static_cast<uint32_t>(models.motor.kind)<<",\"motor_feature_schema\":"<<tail::steering::feature_schema(models.motor.kind)
            <<",\"motor_material\":"<<static_cast<uint32_t>(models.motor.material)<<",\"material\":"<<static_cast<uint32_t>(models.config.material)
            <<",\"bank_feature_schema\":"<<tail::bank::schema<<",\"transport_time_is_constant_shape_estimate\":true}\n";
    }
    const auto cells = reachable_cells(models.starts.front());
    std::ofstream starts(output / "starts.csv"), cases(output / "cases.csv"),
        reach(output / "coverage.csv"), summary(output / "summary.json");
    for (auto* file : {&starts, &cases, &reach, &summary}) {
        file->exceptions(std::ios::failbit | std::ios::badbit);
        *file << std::setprecision(9);
    }
    starts << "suite,case,archived_row,com_x_m,com_y_m,com_z_m,relative_yaw_rad,exact_godot_start\n";
    write_starts(starts, "diagnostic", diagnostic, models);
    write_starts(starts, "endurance", endurance, models);
    starts.flush();
    cases << "suite,case,outcome,fault,horizon_s,simulated_s,attempted_substeps,accepted_substeps,"
          << "min_clearance_mm,peak_tilt_deg,peak_depth_error_mm,mean_post_launch_speed_mm_s,"
          << "measured_path_mm,unique_cells,qualifying_revisits,outside_reference_cells,"
          << "perimeter_time_s,max_stall_s,decisions,keep,left,right,pass,mean_requested_speed_mm_s,"
          << "mean_instant_COM_speed_mm_s,perimeter_net_revolutions,max_stall_controls\n";

    int attempted = 0, accepted = 0, clearance_stops = 0, other_faults = 0;
    const auto record = [&](const char* suite, const std::vector<Case>& results, std::set<Cell>& visited) {
        int passes = 0;
        for (const auto& row : results) {
            const double moving_seconds = double(row.measured_windows) * motion_window_controls / controls_per_second;
            cases << suite << ',' << row.start.name << ',' << row.outcome << ',' << row.fault << ','
                  << row.horizon_s << ',' << double(row.accepted) / samples_per_second << ','
                  << row.attempted << ',' << row.accepted << ',';
            write_number(cases, 1000. * row.min_gap_m);
            cases << ',' << row.max_tilt_deg << ',' << 1000.f * row.max_depth_error_m << ',';
            if (moving_seconds > 0) cases << 1000. * row.path_m / moving_seconds;
            cases << ',' << 1000. * row.path_m << ',' << row.visited.size() << ',' << row.repeats << ','
                  << row.outside_reference.size() << ',' << double(row.perimeter_controls) / controls_per_second
                  << ',' << double(row.max_stall_controls) / controls_per_second << ',' << row.decisions
                  << ',' << row.keep << ',' << row.left << ',' << row.right << ',' << row.pass
                  << ',' << (row.speed_samples?1000.*row.requested_speed_sum_m_s/row.speed_samples:0)
                  << ',' << (row.speed_samples?1000.*row.actual_speed_sum_m_s/row.speed_samples:0)
                  << ',' << std::abs(row.perimeter_angle_rad)/(2.*tail::pi) << ',' << row.max_stall_controls << '\n';
            attempted += row.attempted;
            accepted += row.accepted;
            if (row.fault == 2) ++clearance_stops;
            if (row.fault != 0 && row.fault != 2) ++other_faults;
            if (row.pass) ++passes;
            visited.insert(row.visited.begin(), row.visited.end());
        }
        cases.flush();
        return passes;
    };

    std::set<Cell> visited, endurance_visited;
    const auto outcomes = run_parallel(diagnostic, diagnostic_seconds, 8, models, cells, output, deadline);
    const int diagnostic_passes = record("diagnostic", outcomes, visited);
    const bool diagnostic_passed =
        diagnostic_passes == static_cast<int>(diagnostic.size()) && 5 * visited.size() >= cells.size();
    int endurance_passes = 0, endurance_attempts = 0;
    if (diagnostic_passed) {
        const auto long_outcomes = run_parallel(endurance, endurance_seconds, 14, models, cells, output, deadline);
        endurance_attempts = static_cast<int>(long_outcomes.size());
        endurance_passes = record("endurance", long_outcomes, endurance_visited);
    }
    const bool passed = diagnostic_passed && endurance_passes == static_cast<int>(endurance.size());
    if (attempted > substep_cap) throw std::runtime_error("Held-out physical substep cap exceeded");
    reach << "center_x_m,center_z_m,diagnostic_visited,endurance_visited\n";
    for (const auto& cell : cells)
        reach << cell.first * cell_size_m << ',' << cell.second * cell_size_m
              << ',' << visited.count(cell) << ',' << endurance_visited.count(cell) << '\n';

    summary << "{\n"
            << "  \"pass\": " << (passed ? "true" : "false") << ",\n"
            << "  \"steering_mode\": \"" << chooser::mode_name() << "\",\n"
            << "  \"steering_request_schema\": " << chooser::schema << ",\n"
            << "  \"motor_feedback_mode\": \"whole-beat-program\",\n"
            << "  \"motor_kind\": " << static_cast<uint32_t>(models.motor.kind) << ",\n"
            << "  \"material\": " << static_cast<uint32_t>(models.config.material) << ",\n"
            << "  \"diagnostic_passes\": " << diagnostic_passes << ",\n"
            << "  \"diagnostic_cases\": " << diagnostic.size() << ",\n"
            << "  \"endurance_passes\": " << endurance_passes << ",\n"
            << "  \"endurance_attempts\": " << endurance_attempts << ",\n"
            << "  \"clearance_stops\": " << clearance_stops << ",\n"
            << "  \"clearance_stops_are_guard_stops_not_contacts\": true,\n"
            << "  \"other_native_faults\": " << other_faults << ",\n"
            << "  \"reachable_50mm_cells_estimate\": " << cells.size() << ",\n"
            << "  \"diagnostic_visited_cells\": " << visited.size() << ",\n"
            << "  \"diagnostic_coverage_fraction\": " << double(visited.size()) / cells.size() << ",\n"
            << "  \"endurance_visited_cells\": " << endurance_visited.size() << ",\n"
            << "  \"attempted_substeps\": " << attempted << ",\n"
            << "  \"accepted_substeps\": " << accepted << ",\n"
            << "  \"substep_cap\": " << substep_cap << ",\n"
            << "  \"resets\": 0,\n"
            << "  \"CPU_parallel_workers_maximum\": 12,\n"
            << "  \"motor_action_controls\": 4,\n"
            << "  \"exact_original_20ms_coverage_and_halfsecond_motion_endpoints\": true,\n"
            << "  \"coverage_denominator_is_fixed_posture_estimate\": true,\n"
            << "  \"optimizer_updates\": 0,\n"
            << "  \"internal_elapsed_s\": " << std::chrono::duration<double>(Clock::now() - begin).count()
            << "\n}\n";
    std::cout << "diagnostic=" << diagnostic_passes << '/' << diagnostic.size()
              << " endurance=" << endurance_passes << '/' << endurance_attempts
              << " coverage=" << visited.size() << '/' << cells.size() << " clearance_stops=" << clearance_stops
              << " accepted_substeps=" << accepted << " attempted_substeps=" << attempted << '\n';
    return passed ? 0 : 1;
}
// Separate continuous-coverage assessment. Original qualification above is
// unchanged, including its fixtures, horizons and pass thresholds.
int evaluate_coverage(const Models& models, const fs::path& output, Clock::time_point begin) {
    constexpr int horizon = 1800;
    constexpr int work_limit = int(endurance.size()) * horizon * samples_per_second;
    const auto deadline = begin + std::chrono::seconds(60);
    if (models.starts.size() != 12 || !fs::create_directory(output))
        throw std::runtime_error("Coverage review needs 12 starts and a new directory");
    fs::create_directory(output / "traces");
    const auto cells = reachable_cells(models.starts.front());
    const auto cases = run_parallel(endurance, horizon, 0, models, cells, output, deadline);
    std::ofstream detail(output / "cell-visits.csv");
    detail.exceptions(std::ios::failbit|std::ios::badbit);
    detail << "case,x_index,z_index,in_reference,first_entry_control,first_credit_control,longest_stay_controls,entries\n";
    for(const auto& row:cases) for(const auto& [cell,v]:row.coverage_detail)
        detail<<row.start.name<<','<<cell.first<<','<<cell.second<<','<<cells.count(cell)<<','
              <<v.first_entry<<','<<v.first_credit<<','<<v.longest_stay<<','<<v.entries<<'\n';
    std::ofstream table(output / "cases.csv"), map(output / "coverage.csv"), summary(output / "summary.json");
    for (auto* file : {&table,&map,&summary}) {file->exceptions(std::ios::failbit|std::ios::badbit); *file<<std::setprecision(10);}
    table<<"case,simulated_s,physical_pass,fault,unique_cells,coverage_fraction,outside_reference_cells,min_clearance_mm,max_stall_s,mean_speed_mm_s,tilt_deg,depth_error_mm,keep,left,right,attempted_substeps,accepted_substeps,max_stall_controls\n";
    map<<"x_m,z_m"; for(const auto& row:cases) map<<','<<row.start.name; map<<'\n';
    int passes=0, coverage_passes=0, attempted=0, accepted=0, faults=0;
    double minimum=1, mean=0; std::set<Cell> all;
    for(const auto& row:cases){
        const double fraction=double(row.visited.size())/cells.size();
        minimum=std::min(minimum,fraction);mean+=fraction; all.insert(row.visited.begin(),row.visited.end());
        passes+=row.pass;coverage_passes+=row.pass&&fraction>=.8;faults+=row.fault!=0;
        attempted+=row.attempted;accepted+=row.accepted;
        const double moving_seconds=double(row.measured_windows)*motion_window_controls/controls_per_second;
        table<<row.start.name<<','<<double(row.accepted)/samples_per_second<<','<<row.pass<<','<<row.fault<<','<<row.visited.size()<<','<<fraction<<','<<row.outside_reference.size()<<','<<1000.*row.min_gap_m<<','<<double(row.max_stall_controls)/controls_per_second<<','<<(moving_seconds>0?1000.*row.path_m/moving_seconds:0)<<','<<row.max_tilt_deg<<','<<1000.*row.max_depth_error_m<<','<<row.keep<<','<<row.left<<','<<row.right<<','<<row.attempted<<','<<row.accepted<< ',' << row.max_stall_controls << '\n';
    }
    for(const auto& cell:cells){map<<cell.first*cell_size_m<<','<<cell.second*cell_size_m;for(const auto& row:cases) map<<','<<row.visited.count(cell);map<<'\n';}
    if(attempted>work_limit) throw std::runtime_error("Continuous coverage work cap exceeded");
    const bool pass=passes==int(cases.size())&&coverage_passes==int(cases.size());
    summary<<"{\"schema\":1,\"mode\":\"individual-continuous-coverage\",\"pass\":"<<(pass?"true":"false")<<",\"cases\":"<<cases.size()<<",\"horizon_s\":"<<horizon<<",\"physical_passes\":"<<passes<<",\"coverage_80_percent_passes\":"<<coverage_passes<<",\"minimum_individual_coverage\":"<<minimum<<",\"mean_individual_coverage\":"<<mean/cases.size()<<",\"union_cells\":"<<all.size()<<",\"reference_cells\":"<<cells.size()<<",\"denominator_is_fixed_posture_estimate\":true,\"faults\":"<<faults<<",\"resets\":0,\"attempted_substeps\":"<<attempted<<",\"accepted_substeps\":"<<accepted<<",\"substep_cap\":"<<work_limit<<",\"optimizer_updates\":0,\"wall_s\":"<<std::chrono::duration<double>(Clock::now()-begin).count()<<"}\n";
    std::cout<<"individual coverage min="<<minimum<<" mean="<<mean/cases.size()<<" physical="<<passes<<"/4 coverage80="<<coverage_passes<<"/4\n";
    return pass?0:1;
}
} // namespace

Start place_shore_fixture(const Models& models,int phase,float ray_x,float ray_z,float heading,double gap_m,const char* name,bool qualified=false){
    Start fixture{name,size_t(phase),0,0,heading,false};float low=0,high=.95f;
    const auto& archived=models.starts.at(phase);
    for(int k=0;k<22;++k){const float radius=.5f*(low+high);fixture.x_radius=ray_x*radius;fixture.z_radius=ray_z*radius;
        chooser::World w{};chooser::initialize(w,archived,horizontal_place(fixture,archived),yaw_offset(fixture,archived),models.motor.kind,models.config);
        const auto gap=qualified?tail::shoreline_clearance_m(larger_pond,w.motor.navigation.motion.body,w.pose):
            tail::submerged_gap_m(larger_pond,w.motor.navigation.motion.body,w.pose);if(gap>=gap_m)low=radius;else high=radius;}
    fixture.x_radius=ray_x*low;fixture.z_radius=ray_z*low;
    return fixture;
}
Start close_shore_fixture(const Models& models,int phase,int bank_side,int direction,const char* name){
    const float heading=bank_side==0?90.f*direction:(direction>0?0.f:180.f);
    return place_shore_fixture(models,phase,bank_side==0?1.f:0.f,bank_side==1?1.f:0.f,heading,.015,name);
}
int north_validation(const Models& models,const fs::path& output,Clock::time_point begin) {
    if(models.starts.size()!=12 || !fs::create_directory(output))
        throw std::runtime_error("Expected validation poses and an unused directory");
    fs::create_directory(output/"traces");
    const auto reachable=reachable_cells(models.starts.front());
    std::array<Start,8> shore{};
    std::array<std::string,8> names;
    int n=0;
    for(int phase:{8,9}) for(int side:{-1,1}) for(int sign:{-1,1}) {
        const float theta=radians(90.f+side*(phase==8?1.5f:2.5f));
        const float x=std::cos(theta),z=std::sin(theta);
        const float tangent=std::atan2(x/larger_pond.water_radius_x_m,z/larger_pond.water_radius_z_m);
        const float heading=tangent*180.f/tail::pi+(sign<0?180.f:0.f);
        names[n]="validation_"+std::to_string(n);
        shore[n]=place_shore_fixture(models,phase,x,z,heading,phase==8?.014:.017,names[n].c_str());
        ++n;
    }
    auto open=endurance;
    for(size_t i=0;i<open.size();++i) {
        open[i].exact_godot=false;
        open[i].x_radius+=i%2?.041f:-.041f;
        open[i].z_radius+=i<2?.037f:-.037f;
        open[i].heading_deg+=i%2?12.f:-12.f;
    }
    std::ofstream starts(output/"starts.csv");
    starts<<"suite,case,archived_row,com_x_m,com_y_m,com_z_m,relative_yaw_rad,exact_godot_start\n";
    write_starts(starts,"selection-bank",shore,models);
    write_starts(starts,"selection-open",open,models);
    const auto deadline=begin+std::chrono::seconds(runtime_limit_s);
    const auto banks=run_parallel(shore,180,3,models,reachable,output,deadline);
    const auto retention=run_parallel(open,endurance_seconds,14,models,reachable,output,deadline);
    std::ofstream cases(output/"cases.csv");
    cases<<"suite,case,fault,pass,accepted_substeps,min_clearance_mm,max_stall_controls,close_s,unique_cells\n";
    for(const auto* suite:{&banks,&retention}) for(const auto& row:*suite) {
        if(row.fault!=0 && row.fault!=2) throw std::runtime_error("Unexpected native validation fault");
        if(!row.fault && row.accepted!=row.horizon_s*samples_per_second)
            throw std::runtime_error("Incomplete validation trajectory");
        cases<<(suite==&banks?"bank":"open")<<','<<row.start.name<<','<<row.fault<<','<<row.pass
             <<','<<row.accepted<<','<<row.min_gap_m*1000<<','<<row.max_stall_controls<<','
             <<double(row.perimeter_controls)/controls_per_second<<','<<row.visited.size()<<'\n';
    }
    return 0;
}
int evaluate_close_shore(const Models& models,const fs::path& output,Clock::time_point begin){
    if(!fs::create_directory(output))throw std::runtime_error("Close-shore output must be unused");fs::create_directory(output/"traces");
    const auto cells=reachable_cells(models.starts.front());std::vector<std::future<Case>> pending;
    std::vector<std::string> names;names.reserve(8);for(int phase:{8,9})for(int bank_side:{0,1})for(int direction:{-1,1})
        names.push_back("phase"+std::to_string(phase)+"-bank"+std::to_string(bank_side)+"-direction"+std::to_string(direction));
    std::ofstream starts(output/"starts.csv");starts<<std::setprecision(10)<<"case,phase,x_radius,z_radius,heading_deg,initial_certified_gap_mm\n";
    int index=0;
    for(int phase:{8,9})for(int bank_side:{0,1})for(int direction:{-1,1}){
        const auto fixture=close_shore_fixture(models,phase,bank_side,direction,names[index++].c_str());
        const auto& archived=models.starts[phase];
        chooser::World placed{};chooser::initialize(placed,archived,horizontal_place(fixture,archived),yaw_offset(fixture,archived),models.motor.kind,models.config);
        const float gap=float(tail::submerged_gap_m(larger_pond,placed.motor.navigation.motion.body,placed.pose));
        if(gap<.015f||gap>.01501f)throw std::runtime_error("Close-shore fixture geometry failed");
        starts<<fixture.name<<','<<phase<<','<<fixture.x_radius<<','<<fixture.z_radius<<','<<fixture.heading_deg<<','<<gap*1000<<'\n';
        pending.push_back(std::async(std::launch::async,[&,fixture]{return run_case(fixture,180,3,models,cells,output,begin+std::chrono::seconds(30));}));
    }
    std::ofstream table(output/"cases.csv");table<<std::setprecision(10)<<"case,pass,fault,simulated_s,close_time_s,mean_COM_speed_mm_s,min_clearance_mm,max_stall_s,tilt_deg,depth_error_mm,near_revolutions,path_mm,attempted_substeps,accepted_substeps,max_stall_controls\n";
    int passes=0,near_cases=0,faults=0,work=0,accepted_work=0;double near_total=0,max_stall=0;
    for(auto& future:pending){const auto row=future.get();const double near_seconds=double(row.perimeter_controls)/50;
        if(row.fault==0&&row.accepted!=144000)throw std::runtime_error("Close-shore assessment incomplete");
        const double moving=double(row.measured_windows)*.5,mean=moving>0?1000*row.path_m/moving:0;
        passes+=row.pass;near_cases+=row.pass&&near_seconds>=15;faults+=row.fault!=0;near_total+=near_seconds;
        max_stall=std::max(max_stall,row.max_stall_controls/50.);work+=row.attempted;accepted_work+=row.accepted;
        if(row.fault!=0&&row.fault!=2)throw std::runtime_error("Close-shore native fault");
        table<<row.start.name<<','<<row.pass<<','<<row.fault<<','<<row.accepted/800.<<','<<near_seconds<<','<<mean<<','<<row.min_gap_m*1000<<','<<row.max_stall_controls/50.<<','
            <<row.max_tilt_deg<<','<<row.max_depth_error_m*1000<<','<<std::abs(row.perimeter_angle_rad)/(2*tail::pi)<<','<<row.path_m*1000<<','<<row.attempted<<','<<row.accepted<< ',' << row.max_stall_controls << '\n';
    }
    if(work>1152000)throw std::runtime_error("Close-shore work cap exceeded");
    const bool pass=passes==8&&near_cases>=4&&max_stall<=8.14;
    std::ofstream summary(output/"summary.json");summary<<std::setprecision(10)<<"{\"mode\":\"close-shore\",\"pass\":"<<(pass?"true":"false")<<",\"cases\":8,\"passes\":"<<passes
        <<",\"near_cases\":"<<near_cases<<",\"mean_close_time_s\":"<<near_total/8<<",\"max_stall_s\":"<<max_stall<<",\"faults\":"<<faults
        <<",\"attempted_substeps\":"<<work<<",\"accepted_substeps\":"<<accepted_work<<",\"optimizer_updates\":0,\"resets\":0,\"wall_s\":"<<std::chrono::duration<double>(Clock::now()-begin).count()<<"}\n";
    std::cout<<"close-shore "<<passes<<"/8, near "<<near_cases<<"/8, mean close "<<near_total/8<<"s\n";return pass?0:1;
}
#include "open-water-validation.h"
#include "moving-start-validation.h"
#include "shore-boundary-validation.h"
#include "close_shore_probe.h"
#include "learning_signal_audit.h"
#include "open_approach_audit.h"
#include "moving_start_recovery.h"
#ifdef CUDARL_TURN_EXIT_AUDIT
#include "turn_exit_audit.h"
#endif
int main(int argc, char** argv) {
    try {
        const auto begin = Clock::now();
#ifdef CUDARL_SAMPLED_TEMPERATURE
        const bool screen=argc==9 && (std::string(argv[7])=="--sampled-warm"||std::string(argv[7])=="--sampled-cool");
        if(!screen)throw std::runtime_error("Expected sampled temperature screen");
#else
        const bool screen=argc==9 && (std::string(argv[7])=="--maneuver-screen"
#ifdef CUDARL_CAPTURE_SHORE_DECISIONS
            || std::string(argv[7])=="--capture-approaches"
#endif
        );
#endif
        const bool reserve_parallel=argc==9 && std::string(argv[7])=="--tangent-development";
        bool tangent=reserve_parallel || (argc==9 && std::string(argv[7])=="--tangent-screen");
#ifdef CUDARL_TANGENT_FORK
        const bool release_forks=argc==10 && std::string(argv[7])=="--tangent-release";
        tangent=tangent || release_forks;
#endif
        const bool seeded=screen || tangent || (argc==9 && std::string(argv[7])=="--seeded-bank");
        const bool extended=argc==9 && std::string(argv[7])=="--extended-hours";
        const bool coverage=argc==8&&std::string(argv[7])=="--continuous-coverage";
        const bool reward_audit = argc==8 && std::string(argv[7])=="--shore-boundary-audit";
        const bool shore=reward_audit || (argc==8&&std::string(argv[7])=="--close-shore");
        const bool open_validation=argc==8&&std::string(argv[7])=="--open-validation";
        const bool moving_validation=argc==8&&std::string(argv[7])=="--moving-start-validation";
        const bool selection=moving_validation || open_validation || (argc==8&&std::string(argv[7])=="--north-validation");
        const bool probe=argc==9&&std::string(argv[7])=="--close-shore-probe";
        const bool signal=argc==10&&std::string(argv[7])=="--learning-signal";
        const bool moving_recovery_run=argc==11 && std::string(argv[7])=="--moving-recovery";
        bool exit_audit=false;
        const bool long_replay=argc==11 && std::string(argv[7])=="--open-replay-long";
        const bool refine_replay=long_replay || (argc==10 && std::string(argv[7])=="--open-replay-refine");
        const bool open_replay=(argc==10 && std::string(argv[7])=="--open-replay") || refine_replay;
#ifdef CUDARL_TURN_EXIT_AUDIT
        exit_audit=argc==11 && std::string(argv[7])=="--turn-exit";
#endif
        if (argc != 7&&!coverage&&!shore&&!selection&&!probe&&!signal&&!exit_audit&&!open_replay&&!moving_recovery_run&&!seeded&&!extended) throw std::runtime_error("Invalid rate_chooser_eval arguments");
        Models models;
        models.audit_shore_reward=reward_audit;
        models.gait=tail::read_navigation_weights(argv[1],tail::NavigationMode::Gait);
        models.motor=tail::steering::read_model(argv[2]);
        fs::path selector=fs::u8path(argv[3]);
#ifdef CUDARL_REQUEST_DURATION
        if(selector.extension()==".duration"){
            const auto model=selector;
            selector=model.parent_path()/"actor.bin";
            models.duration_weights=tail::request_duration::load(model.u8string(),
                cudarl::checkpoint::checksum(cudarl::checkpoint::read(selector.u8string())));
        }
#endif
#ifdef CUDARL_SPLIT_EVAL
        static_assert(chooser::inputs==65 && chooser::actions==15 && chooser::default_observation_mode==6);
        if(!screen&&!reserve_parallel&&!coverage)throw std::runtime_error("Unsupported split chooser evaluation");
        models.split_policy=cudarl::split::load(selector.u8string(),
            cudarl::checkpoint::checksum(cudarl::checkpoint::read(argv[2])),
            tail::distant_map::identity,tail::dual_forecast::identity);
        models.distant_feedback=chooser::default_observation_mode;
#else
        models.policy=chooser::read_weights(selector.u8string(),&models.distant_feedback);
#endif
#ifdef CUDARL_SAMPLED_TEMPERATURE
        models.inverse_temperature=std::string(argv[7])=="--sampled-warm"?1.f:2.f;
        models.sampling_seed=uint32_t(std::stoul(argv[8]));
#endif
#ifdef CUDARL_TANGENT_FORK
        if(release_forks)
            models.fork_critic=learning_signal::read_critic(argv[9],models,4,chooser::inputs,1200,CUDARL_RATE_TASK_ID);
#endif
        if(models.distant_feedback&&!tail::distant::geometry_matches(larger_pond))throw std::runtime_error("Coverage map geometry differs");
        models.starts=tail::read_navigation_worlds(argv[4]);
        models.config.study=tail::steering::Study::Rate;
        models.config.material=tail::steering::read_material(argv[6]);
        if(models.motor.kind<tail::steering::Kind::ProgramScalar||models.motor.material!=models.config.material)
            throw std::runtime_error("Chooser motor/material binding differs");
        models.packed_motor=models.motor.weights;
        models.packed_motor.insert(models.packed_motor.end(),models.motor.frozen_skip.begin(),models.motor.frozen_skip.end());
        tail::fast::validate_frozen_gait(models.gait);
        try { legacy::read_weights(argv[3]); } catch(const std::exception&) { models.old_loader_rejected=true; }
        if(!models.old_loader_rejected)throw std::runtime_error("Old chooser loader accepted incompatible rate model");
        if(signal)return learning_signal::run(models,argv[5],argv[8],argv[9],begin);
        if(seeded)return shore_boundary::seeded(models,argv[5],uint32_t(std::stoul(argv[8],nullptr,0)),begin,screen,tangent,reserve_parallel,std::string(argv[7])=="--capture-approaches");
        if(extended)return shore_boundary::hours(models,argv[5],std::stoi(argv[8]),begin);
        if(moving_recovery_run)return moving_recovery::run(models,argv[5],argv[8],argv[9],argv[10],begin);
        if(open_replay)return open_approach::run(models,argv[5],argv[8],argv[9],begin,refine_replay,long_replay?argv[10]:nullptr);
        if(open_validation)return open_water_validation::run(models,argv[5],begin);
        if(moving_validation)return moving_start_validation::run(models,argv[5],begin);
        if(selection)return north_validation(models,argv[5],begin);
#ifdef CUDARL_TURN_EXIT_AUDIT
        if(exit_audit)return turn_exit::run(models,argv[5],argv[8],argv[9],argv[10],begin);
#endif
        return probe?close_probe::run(models,argv[5],argv[8],begin):(shore?evaluate_close_shore(models,argv[5],begin):(coverage?evaluate_coverage(models,argv[5],begin):evaluate(models, argv[5], begin)));
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 2;
    }
}

// Whole-pond qualification evaluator (CPU, deterministic argmax, inference only).
//
// Runs long individual swims and scores, per swim: physical survival (no
// native fault, guard stop or reset), coverage of the same 345-cell reference
// map used for the installed chooser's 43.91% baseline, and coverage of the
// larger set of cells a swimmer can occupy at that depth under the local
// certificate. The installed appended-16 chooser can be run through the same
// harness (--baseline) for a matched comparison.
#include "whole_pond.h"
#include "habitat_config.h"
#include "nn/mlp_cpu.h"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <random>
#include <memory>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace {
namespace tail = cudarl::flexible_tail;
namespace wp = tail::whole_pond;
namespace rc = tail::rate_chooser;
namespace physics = cudarl::physics;
namespace fs = std::filesystem;
using Cell = std::pair<int, int>;
constexpr float cell_m = .05f;
constexpr int controls_per_second = 50;

Cell cell_at(physics::V p) {
    return {int(std::floor(p.x / cell_m + .5f)), int(std::floor(p.z / cell_m + .5f))};
}

struct Start {
    std::string name;
    int row = 0, depth_mm = 0;
    physics::V position{};
    float heading_rad = 0;
    bool exact = false; // archived pose unchanged (the Godot rest start)
};

struct Models {
    std::vector<float> gait, motor, policy;
    bool symmetric = false; // version-5 chooser: average with the mirror image
    tail::steering::Kind kind{};
    tail::steering::Config config{};
    std::vector<tail::NavigationWorld> rows; // every archived start row, any depth
    bool baseline = false;
    int baseline_mode = 0;
    uint32_t sample_seed = 0; // nonzero: sample the policy (seeded per case) instead of argmax
    float temperature = 1.f;
    int hold = -1; // diagnostic: always request this action
    float speed_override = 0.f; // diagnostic: --speed-mm S replaces the requested speed after every decision
    int turn_action = -1; // diagnostic: --turn-at-12s A requests action A once at 12 s (with --hold)
    bool raw_seed = false; // seed each case with sample_seed itself (Godot bridge parity)
    float step_deg = 0; // diagnostic: hold straight and jump the requested heading by +-step_deg every 12 s
    float reach_margin_m = 0; // --reach-margin-mm: a cell counts as reachable only if the body fits there with this much wet clearance
    int branch = 0; // --branch N: after a guard stop, replay N continuations with fresh samples from 4, 8, 12 and 16 s earlier
};

struct Outcome {
    Start start;
    int fault = 0;
    double seconds = 0, min_gap_m = 1, path_m = 0, max_stall_s = 0, near_s = 0;
    std::set<Cell> visited;
    int decisions = 0, straight = 0, left = 0, right = 0;
    int zero_run = 0, longest_zero_run = 0; // consecutive zero-rate requests
    std::vector<std::pair<float, float>> track; // COM (x, z) every 0.8 s, for path metrics
    uint64_t substeps = 0;
};

int depth_mm(const tail::NavigationWorld& row) { return int(std::lround(-1000. * tail::snapshot(row.motion.body).com_m.y)); }

std::set<Cell> local_reachable(const Models& m, int row) {
    std::set<Cell> cells;
    const auto& src = m.rows[row];
    for (int x = -20; x <= 20; ++x) for (int z = -14; z <= 14; ++z) {
        for (int h = 0; h < 8; ++h) {
            rc::World w{};
            const auto incoming = src.legs[src.active_leg].heading;
            const auto target = physics::axis_rotation({0, 1, 0}, h * tail::pi / 4).rotate({1, 0, 0});
            const float yaw = std::atan2(physics::cross(incoming, target).y, physics::dot(incoming, target));
            rc::initialize(w, src, {x * cell_m, 0, z * cell_m}, yaw, m.kind, m.config);
            if (!w.fault && tail::motion_wet_gap_m(larger_pond, w.motor.navigation.motion.body, w.pose) > m.reach_margin_m) {
                cells.emplace(x, z); break;
            }
        }
    }
    return cells;
}

double course_error_deg(const rc::World& w) {
    const auto sample = tail::fast::feedback_sample(w.motor);
    return sample.reliable ? tail::yaw_offset_error(sample.velocity_m_s, w.motor.navigation.motion.request.heading) * 180. / tail::pi : 0.;
}
double speed_mm_s(const rc::World& w) {
    const auto sample = tail::fast::feedback_sample(w.motor);
    auto v = sample.velocity_m_s; v.y = 0;
    return sample.reliable ? 1000. * physics::norm(v) : 0.;
}

Outcome run(const Start& s, const Models& m, int horizon_s, const fs::path& trace_dir) {
    Outcome o; o.start = s;
    const auto& src = m.rows[s.row];
    rc::World w{};
    float yaw = 0;
    physics::V position = tail::chooser::horizontal(tail::snapshot(src.motion.body).com_m);
    if (!s.exact) {
        position = s.position;
        const auto incoming = src.legs[src.active_leg].heading;
        const auto target = physics::axis_rotation({0, 1, 0}, s.heading_rad).rotate({1, 0, 0});
        yaw = std::atan2(physics::cross(incoming, target).y, physics::dot(incoming, target));
    }
    rc::initialize(w, src, position, yaw, m.kind, m.config);
    if (w.fault) { o.fault = 100 + w.fault; return o; }
    cudarl::nn::CpuMlp<float> actor(m.baseline ? rc::actor_spec() : wp::actor_spec());
    actor.params() = m.policy;
    std::ofstream trace;
    if (!trace_dir.empty()) {
        trace.open(trace_dir / (s.name + ".csv"));
        trace << std::setprecision(7) << "time_s,x,y,z,action,gap_mm,cells,course_error_deg,speed_mm_s\n";
    }
    Cell cell = cell_at(w.pose.com_m); physics::V entry = w.pose.com_m; int entry_control = 0; bool credited = false;
    physics::V last = w.pose.com_m;
    double stall = 0;
    const int limit = horizon_s * controls_per_second;
    std::mt19937 rng(m.raw_seed ? m.sample_seed : m.sample_seed ^ uint32_t(std::hash<std::string>{}(s.name)));
    float symmetric_out[wp::actions]{};
#ifdef CUDARL_WHOLE_POND_STALE
    auto stale = std::make_unique<wp::Stale>(); bool stale_started = false;
    struct Saved { rc::World w; wp::Stale stale; double t; };
    std::vector<std::unique_ptr<Saved>> saved; // every 4 s, newest last (branch diagnostic)
    // One continuation from a saved state with its own sample stream: true if it survives `seconds`.
    const auto survives = [&](const Saved& from, uint32_t seed, double seconds) {
        auto cw = std::make_unique<rc::World>(from.w); auto cs = std::make_unique<wp::Stale>(from.stale);
        std::mt19937 r2(seed); float sym[wp::actions];
        const int end = cw->motor.navigation.motion.controls + int(seconds * controls_per_second);
        while (!cw->fault && cw->motor.navigation.motion.controls < end) {
            if (rc::ready(*cw)) {
                wp::stale_update(*cs, larger_pond, cw->pose.com_m, cw->motor.navigation.motion.controls);
                float in[wp::inputs], f[wp::actions], mirrored[wp::inputs];
                wp::observe(*cw, *cs, larger_pond, in); actor.forward(in, 1);
                const float* out = actor.output();
                if (m.symmetric) { std::copy(out, out + wp::actions, f); wp::mirror_inputs(in, mirrored); actor.forward(mirrored, 1); wp::symmetric_logits(f, actor.output(), sym); out = sym; }
                if (!wp::accept(*cw, wp::sample_action(out, r2, m.temperature))) return false;
            }
            rc::advance(*cw, m.gait.data(), m.motor.data(), larger_pond, 4);
        }
        return !cw->fault;
    };
#endif
    while (!w.fault && w.motor.navigation.motion.controls < limit) {
        if (rc::ready(w)) {
            int choice;
            if (m.baseline) {
                float in[rc::inputs]; rc::observe(w, larger_pond, in, m.baseline_mode); actor.forward(in, 1);
            } else {
#ifdef CUDARL_WHOLE_POND_STALE
                if (!stale_started) { wp::stale_reset(*stale); stale_started = true; }
                wp::stale_update(*stale, larger_pond, w.pose.com_m, w.motor.navigation.motion.controls);
                float in[wp::inputs]; wp::observe(w, *stale, larger_pond, in); actor.forward(in, 1);
                if (m.symmetric) {
                    float f[wp::actions], mirrored[wp::inputs];
                    std::copy(actor.output(), actor.output() + wp::actions, f);
                    wp::mirror_inputs(in, mirrored); actor.forward(mirrored, 1);
                    wp::symmetric_logits(f, actor.output(), symmetric_out);
                }
#else
                float in[wp::inputs]; wp::observe(w, larger_pond, in); actor.forward(in, 1);
#endif
            }
            const float* out = m.symmetric ? symmetric_out : actor.output();
            choice = int(std::max_element(out, out + wp::actions) - out);
            if (m.hold >= 0) choice = m.hold;
            if (m.turn_action >= 0 && w.motor.navigation.motion.controls >= 12 * controls_per_second && w.motor.navigation.motion.controls < 12 * controls_per_second + 40) choice = m.turn_action;
            else if (m.sample_seed) choice = wp::sample_action(out, rng, m.temperature);
            if (m.step_deg != 0.f && wp::actions == 15) {
                choice = 12; // 12 mm/s, zero course rate
                const int k = w.motor.navigation.motion.controls / (12 * controls_per_second);
                if (k >= 1 && w.motor.navigation.motion.controls % (12 * controls_per_second) < 40) {
                    const auto turn = physics::axis_rotation({0.f, 1.f, 0.f}, (k % 2 ? 1.f : -1.f) * m.step_deg * tail::pi / 180.f);
                    auto& nav = w.motor.navigation;
                    for (int leg = 0; leg < nav.leg_count; ++leg) nav.legs[leg].heading = turn.rotate(nav.legs[leg].heading);
                    tail::prepare_navigation(nav);
                }
            }
#ifdef CUDARL_WHOLE_POND_STALE
            if (m.branch && o.decisions % 5 == 0) { // state before this decision's action
                saved.push_back(std::make_unique<Saved>(Saved{w, *stale, w.motor.navigation.motion.controls * .02}));
                if (saved.size() > 16) saved.erase(saved.begin()); // 64 s back
            }
#endif
            if (!(m.baseline ? rc::accept(w, choice) : wp::accept(w, choice))) { o.fault = 6; break; }
            if (m.speed_override > 0.f) w.config.target_speed_m_s = m.speed_override;
            ++o.decisions;
            if (tail::shoreline_clearance_m(larger_pond, w.motor.navigation.motion.body, w.pose) < .020) o.near_s += .8;
#ifdef CUDARL_WHOLE_POND_COMMIT
            const float rate = m.baseline ? rc::action_rate_deg_s(choice) : wp::commit_offset_deg(choice);
#else
            const float rate = rc::action_rate_deg_s(choice);
#endif
            (rate == 0 ? o.straight : rate > 0 ? o.left : o.right)++;
            o.zero_run = rate == 0 ? o.zero_run + 1 : 0; o.longest_zero_run = std::max(o.longest_zero_run, o.zero_run);
            if (trace.is_open())
                trace << w.motor.navigation.motion.controls * .02 << ',' << w.pose.com_m.x << ',' << w.pose.com_m.y << ','
                      << w.pose.com_m.z << ',' << choice << ','
                      << 1000 * tail::shoreline_clearance_m(larger_pond, w.motor.navigation.motion.body, w.pose) << ','
                      << o.visited.size() << ',' << course_error_deg(w) << ',' << speed_mm_s(w) << '\n';
        }
        // The motor runs at its trained 80 ms cadence: four 20 ms controls per call.
        const int before = w.motor.navigation.motion.controls;
        const auto step = rc::advance(w, m.gait.data(), m.motor.data(), larger_pond, std::min(4, limit - before));
        o.substeps += step.attempted_substeps;
        const double gap = w.gap_m;
        o.min_gap_m = std::min(o.min_gap_m, gap);
        if (w.fault) break;
        const auto& motion = w.motor.navigation.motion;
        for (int control = before + 1; control <= motion.controls; ++control) {
            const int back = motion.controls - control;
            const auto com = back == 0 ? w.pose.com_m
                : motion.history[(motion.history_next + tail::turn_history_controls - back) % tail::turn_history_controls];
            o.path_m += physics::norm(tail::chooser::horizontal(com - last)); last = com;
            if (control % 40 == 0) o.track.emplace_back(com.x, com.z);
            const auto now = cell_at(com);
            if (now != cell) { cell = now; entry = com; entry_control = control; credited = false; }
            if (!credited && control - entry_control >= controls_per_second &&
                physics::norm(tail::chooser::horizontal(com - entry)) >= .006f) {
                credited = true; o.visited.insert(cell);
            }
        }
        stall = w.stall_s; o.max_stall_s = std::max(o.max_stall_s, stall);
    }
#ifdef CUDARL_WHOLE_POND_STALE
    if (m.branch && w.fault && !saved.empty()) {
        // How avoidable was this stop? Replay from each saved moment with fresh samples.
        std::ostringstream line;
        line << "branch " << s.name << " stop at " << w.motor.navigation.motion.controls * .02 << " s:";
        for (size_t k = saved.size(); k-- > 0;) {
            int ok = 0;
            if ((saved.size() - 1 - k) % 2) continue; // every 8 s
            for (int b = 0; b < m.branch; ++b) ok += survives(*saved[k], 0x9e3779b9u * uint32_t(b + 1) ^ uint32_t(k), 90.);
            line << " from " << std::lround(w.motor.navigation.motion.controls * .02 - saved[k]->t) << " s " << ok << "/" << m.branch;
        }
        std::cout << line.str() << std::endl;
    }
#endif
    o.fault = o.fault ? o.fault : w.fault;
    o.seconds = w.motor.navigation.motion.controls / double(controls_per_second);
    return o;
}

// Naturalness from the actual path (COM every 0.8 s), never from requests. Heading is
// the direction of travel between samples; turn rate is its change over 4 s windows,
// which spans several tail beats.
struct PathMetrics { double straight_share = 0, longest_straight_m = 0, median_radius_m = 0, winding_per_30min = 0; };
PathMetrics path_metrics(const std::vector<std::pair<float, float>>& t) {
    PathMetrics p;
    if (t.size() < 8) return p;
    std::vector<double> h, step;
    for (size_t i = 1; i < t.size(); ++i) {
        const double dx = t[i].first - t[i - 1].first, dz = t[i].second - t[i - 1].second;
        h.push_back(std::atan2(dz, dx)); step.push_back(std::hypot(dx, dz));
    }
    auto wrap = [](double a) { return std::atan2(std::sin(a), std::cos(a)); };
    double winding = 0; for (size_t i = 1; i < h.size(); ++i) winding += wrap(h[i] - h[i - 1]);
    p.winding_per_30min = winding / (2 * tail::pi) * 1800. / (.8 * h.size());
    // Course over 4 s chords (5 decisions, about 40 mm), so tail-beat wobble of
    // the 0.8 s samples does not read as turning: compare consecutive chords.
    std::vector<double> radii; int straight = 0, windows = 0; double run = 0;
    for (size_t i = 10; i < t.size(); ++i, ++windows) {
        const double a1 = std::atan2(t[i - 5].second - t[i - 10].second, t[i - 5].first - t[i - 10].first);
        const double a2 = std::atan2(t[i].second - t[i - 5].second, t[i].first - t[i - 5].first);
        const double turn = std::fabs(wrap(a2 - a1)); // radians over 4 s
        double arc = 0; for (size_t k = i - 5; k < i; ++k) arc += step[k];
        if (turn * 180. / tail::pi / 4. < 1.) { ++straight; run += step[i - 1]; p.longest_straight_m = std::max(p.longest_straight_m, run); }
        else run = 0;
        radii.push_back(turn > 1e-6 ? arc / turn : 1e3);
    }
    p.straight_share = windows ? double(straight) / windows : 0;
    std::nth_element(radii.begin(), radii.begin() + radii.size() / 2, radii.end());
    p.median_radius_m = radii[radii.size() / 2];
    return p;
}

std::set<Cell> read_reference(const fs::path& csv) {
    std::ifstream in(csv); if (!in) throw std::runtime_error("Missing reference coverage map " + csv.string());
    std::string line; std::getline(in, line); std::set<Cell> cells;
    while (std::getline(in, line)) {
        std::stringstream ss(line); std::string x, z; std::getline(ss, x, ','); std::getline(ss, z, ',');
        cells.insert(cell_at({std::stof(x), 0, std::stof(z)}));
    }
    return cells;
}
} // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 10) throw std::runtime_error(
            "Usage: GAIT MOTOR CHOOSER STARTS_A STARTS_B STARTS_C ENDURANCE_STARTS REFERENCE_MAP OUTPUT "
            "[--baseline] [--horizon S] [--random N] [--seed S]");
        Models m;
        m.gait = tail::read_navigation_weights(argv[1], tail::NavigationMode::Gait);
        auto motor = tail::steering::read_model(argv[2]);
        m.kind = motor.kind; m.config.study = tail::steering::Study::Rate; m.config.material = motor.material;
        m.motor = motor.weights; m.motor.insert(m.motor.end(), motor.frozen_skip.begin(), motor.frozen_skip.end());
        std::vector<int> file_first(5, 0);
        for (int f = 0; f < 4; ++f) {
            file_first[f] = int(m.rows.size());
            const auto r = tail::read_navigation_worlds(argv[4 + f]);
            if (r.size() != 12) throw std::runtime_error("Expected 12 archived rows per start file");
            m.rows.insert(m.rows.end(), r.begin(), r.end());
        }
        if (argc > 10 && std::string(argv[10]) == "--inspect") {
            for (const auto& r : m.rows) std::cout << depth_mm(r) << ' ';
            std::cout << '\n';
            return 0;
        }
        const auto reference = read_reference(fs::u8path(argv[8]));
        const fs::path output = fs::u8path(argv[9]);
        int horizon = 1800, random_count = 12; uint32_t seed = 0x5eedbeefu; bool raw_network = false;
        for (int a = 10; a < argc; ++a) {
            const std::string k = argv[a];
            if (k == "--baseline") { if (wp::actions != rc::actions) throw std::runtime_error("--baseline needs the 15-request build"); m.baseline = true; }
            else if (k == "--horizon") horizon = std::stoi(argv[++a]);
            else if (k == "--random") random_count = std::stoi(argv[++a]);
            else if (k == "--raw-seed") m.raw_seed = true;
            else if (k == "--step") m.step_deg = std::stof(argv[++a]);
            else if (k == "--reach-margin-mm") m.reach_margin_m = std::stof(argv[++a]) / 1000.f;
            else if (k == "--raw-network") raw_network = true; // diagnostic: run a version-5 network without its mirror average
            else if (k == "--branch") m.branch = std::stoi(argv[++a]);
            else if (k == "--hold") m.hold = std::stoi(argv[++a]);
            else if (k == "--speed-mm") m.speed_override = std::stof(argv[++a]) / 1000.f;
            else if (k == "--turn-at-12s") m.turn_action = std::stoi(argv[++a]);
            else if (k == "--temperature") m.temperature = std::stof(argv[++a]);
            else if (k == "--sample") m.sample_seed = uint32_t(std::stoul(argv[++a]));
            else if (k == "--seed") seed = uint32_t(std::stoul(argv[++a]));
            else throw std::runtime_error("Unknown option " + k);
        }
        if (m.baseline) m.policy = rc::read_weights(argv[3], &m.baseline_mode);
        else m.policy = wp::read_actor(argv[3], &m.symmetric);
        if (raw_network) m.symmetric = false;
        if (fs::exists(output)) throw std::runtime_error("Output exists");
        fs::create_directories(output / "traces");

        std::vector<Start> starts;
        // The four archived 30-minute starts of the installed chooser, from the
        // endurance start file (argument 7), placed exactly as rate-evaluate does.
        struct E { const char* name; int row; float xr, zr, heading_deg; bool exact; };
        const E endurance[4] = {{"endurance_godot_rest", 0, 0, 0, 0, true}, {"endurance_northeast", 11, .20f, -.36f, 23.f, false},
                                {"endurance_west", 6, -.35f, -.06f, 128.f, false}, {"endurance_southwest", 7, -.16f, .29f, -78.f, false}};
        for (const auto& e : endurance) {
            Start s; s.name = e.name; s.row = file_first[3] + e.row;
            s.position = {e.xr * float(larger_pond.water_radius_x_m), 0, e.zr * float(larger_pond.water_radius_z_m)};
            s.heading_rad = e.heading_deg * tail::pi / 180.f; s.exact = e.exact;
            starts.push_back(s);
        }
        // Held-out random starts from a seed never used in training: any of the
        // 48 archived rows (72-89 mm), any certified position and heading, except
        // that within 100 mm of the bank the start may not point toward it. A start
        // 30 mm from the bank heading straight at it is unrecoverable for every
        // chooser: a 90-degree turn takes 11 s or more and contact comes in ~3 s.
        for (int k = 0; k < random_count; ++k) {
            Start s;
            for (int attempt = 0; attempt < 1000; ++attempt) {
                const uint32_t stream = 7000u + k;
                s.row = int(cudarl::rng::uniform(seed, stream, attempt * 4) * m.rows.size()) % int(m.rows.size());
                s.position = {(2 * cudarl::rng::uniform(seed, stream, attempt * 4 + 1) - 1) * .75f * float(larger_pond.water_radius_x_m), 0,
                              (2 * cudarl::rng::uniform(seed, stream, attempt * 4 + 2) - 1) * .75f * float(larger_pond.water_radius_z_m)};
                s.heading_rad = 2 * tail::pi * cudarl::rng::uniform(seed, stream, attempt * 4 + 3);
                rc::World w{};
                const auto& src = m.rows[s.row];
                const auto incoming = src.legs[src.active_leg].heading;
                const auto target = physics::axis_rotation({0, 1, 0}, s.heading_rad).rotate({1, 0, 0});
                rc::initialize(w, src, s.position, std::atan2(physics::cross(incoming, target).y, physics::dot(incoming, target)), m.kind, m.config);
                if (w.fault) continue;
                const double gap = tail::shoreline_clearance_m(larger_pond, w.motor.navigation.motion.body, w.pose);
                if (gap < .010) continue;
                if (gap < .100 && wp::approaching(larger_pond, s.position, target)) continue;
                break;
            }
            s.name = "random_" + std::to_string(k);
            starts.push_back(s);
        }
        std::map<int, std::set<Cell>> reach;
        for (auto& s : starts) {
            s.depth_mm = depth_mm(m.rows[s.row]);
            if (!reach.count(s.depth_mm)) reach[s.depth_mm] = local_reachable(m, s.row);
        }
        for (const auto& [depth, cells] : reach) { // the reachable cells, for coverage-over-time analysis
            std::ofstream out(output / ("reachable_" + std::to_string(depth) + ".csv"));
            out << "x,z\n"; for (const auto& c : cells) out << c.first << ',' << c.second << '\n';
        }

        std::vector<Outcome> outcomes(starts.size());
        std::atomic<int> next{0};
        std::vector<std::thread> pool;
        const int threads = std::max(1, std::min<int>(int(starts.size()), int(std::thread::hardware_concurrency())));
        for (int t = 0; t < threads; ++t) pool.emplace_back([&]() {
            for (int i; (i = next++) < int(starts.size());) outcomes[i] = run(starts[i], m, horizon, output / "traces");
        });
        for (auto& t : pool) t.join();

        std::ofstream table(output / "cases.csv");
        table << std::setprecision(6)
              << "case,depth_mm,simulated_s,fault,reference_cells,reference_coverage,local_reachable_cells,local_coverage,"
                 "min_gap_mm,near_bank_s,max_stall_s,mean_speed_mm_s,decisions,straight,left,right,substeps,longest_zero_run,straight_path_share,longest_straight_mm,median_radius_mm,winding_per_30min\n";
        int survived = 0; double ref_min = 1, ref_mean = 0, loc_min = 1, loc_mean = 0;
        double path_sum[3]{}; std::vector<double> radius_all; std::map<int, std::pair<int, int>> per_depth;
        for (const auto& o : outcomes) {
            int in_ref = 0, in_loc = 0;
            const auto& r = reach.at(o.start.depth_mm);
            for (const auto& c : o.visited) { in_ref += reference.count(c); in_loc += r.count(c); }
            const double rf = double(in_ref) / reference.size(), lf = double(in_loc) / r.size();
            const bool ok = o.fault == 0 && o.seconds >= horizon;
            survived += ok; ref_min = std::min(ref_min, rf); ref_mean += rf; loc_min = std::min(loc_min, lf); loc_mean += lf;
            table << o.start.name << ',' << o.start.depth_mm << ',' << o.seconds << ',' << o.fault << ','
                  << in_ref << ',' << rf << ',' << in_loc << ',' << lf << ',' << 1000 * o.min_gap_m << ',' << o.near_s << ','
                  << o.max_stall_s << ',' << (o.seconds > 0 ? 1000 * o.path_m / o.seconds : 0) << ',' << o.decisions << ',';
            const auto pm = path_metrics(o.track);
            path_sum[0] += pm.straight_share; path_sum[1] += pm.longest_straight_m; path_sum[2] += std::fabs(pm.winding_per_30min);
            radius_all.push_back(pm.median_radius_m);
            auto& d = per_depth[o.start.depth_mm]; ++d.first; d.second += !ok;
            table << o.straight << ',' << o.left << ',' << o.right << ',' << o.substeps << ',' << o.longest_zero_run << ','
                  << pm.straight_share << ',' << 1000 * pm.longest_straight_m << ',' << 1000 * pm.median_radius_m << ',' << pm.winding_per_30min << '\n';
        }
        const int n = int(outcomes.size());
        std::ofstream summary(output / "summary.json");
        summary << std::setprecision(6) << "{\"chooser\":\"" << (m.baseline ? "baseline" : "whole-pond-v1")
                << "\",\"cases\":" << n << ",\"horizon_s\":" << horizon << ",\"survived\":" << survived
                << ",\"reference_cells\":" << reference.size() << ",\"reference_coverage_min\":" << ref_min
                << ",\"reference_coverage_mean\":" << ref_mean / n << ",\"local_coverage_min\":" << loc_min
                << ",\"local_coverage_mean\":" << loc_mean / n << ",\"optimizer_updates\":0,\"resets\":0}\n";
        std::cout << (m.baseline ? "baseline" : "whole-pond") << ": survived " << survived << "/" << n
                  << " reference coverage min " << ref_min << " mean " << ref_mean / n
                  << " | local min " << loc_min << " mean " << loc_mean / n << '\n';
        std::sort(radius_all.begin(), radius_all.end());
        std::cout << "path: straight " << std::setprecision(3) << 100 * path_sum[0] / n << "% longest straight " << std::setprecision(4)
                  << 1000 * path_sum[1] / n << " mm median radius " << 1000 * radius_all[radius_all.size() / 2]
                  << " mm |winding| " << path_sum[2] / n << " turns/30min | stops by depth";
        for (const auto& [mm, d] : per_depth) std::cout << ' ' << mm << ":" << d.second << "/" << d.first;
        std::cout << '\n';
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 2;
    }
}

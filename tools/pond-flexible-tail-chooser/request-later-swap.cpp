#include "habitat_config.h"
#include "rl/flexible_tail_rate_chooser.h"
#include "rl/flexible_tail_chooser_checkpoint.h"
#include "rl/ppo_math.h"
#include "nn/mlp_cpu.h"
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>

namespace tail = cudarl::flexible_tail;
namespace nav = tail::rate_chooser;
namespace cp = cudarl::checkpoint;
namespace fs = std::filesystem;
using Actor = cudarl::nn::CpuMlp<float>;

int choice(const nav::World& w, Actor& actor, int slot, bool greedy) {
    float observation[nav::inputs], logp[nav::actions];
    nav::observe(w, larger_pond, observation, 6);
    actor.forward(observation, 1);
    cudarl::rl::log_softmax(actor.output(), nav::actions, logp);
    // Sampled replicate zero uses stream 1. Random draws are indexed by
    // the original decision slot, including after an intervention.
    return cudarl::rl::sample_action(logp, nav::actions,
        cudarl::rng::uniform(20261127u, greedy ? 0u : 1u, slot), greedy);
}

void advance(nav::World& w, int action, const float* gait, const float* motor) {
    if (!nav::accept(w, action)) throw std::runtime_error("Invalid request");
    while (!nav::ready(w) && !w.fault)
        nav::advance(w, gait, motor, larger_pond, 4);
    if (w.fault && w.fault != nav::Clearance)
        throw std::runtime_error("Unexpected native fault");
}

void row(std::ostream& out, const nav::World& w, int slot, int action) {
    const auto pos = w.pose.com_m;
    out << slot << ',' << action << ',' << w.accepted_substeps << ',' << w.fault
        << ',' << pos.x << ',' << pos.y << ',' << pos.z << ',' << w.min_gap_m * 1000.
        << ',' << tail::shoreline_clearance_m(larger_pond, w.motor.navigation.motion.body, w.pose) * 1000.
        << '\n';
}

// At each decision on the original sampled path, fork the complete world and
// use greedy inference for every remaining request. Keep the source path independent.
void sweep(nav::World sampled, Actor& actor, const float* gait, const float* motor, const fs::path& dir) {
    std::ofstream path(dir / "sampled-control.csv"), forks(dir / "handoffs.csv");
    path.exceptions(std::ios::badbit | std::ios::failbit);
    forks.exceptions(std::ios::badbit | std::ios::failbit);
    path << std::setprecision(12) << "slot,action,accepted_substeps,fault,x,y,z,min_bound_mm,shore_gap_mm\n";
    forks << std::setprecision(12)
          << "slot,start_substeps,entry_clearance_mm,prior_min_mm,rolling_speed_mm_s,sampled_action,"
             "greedy_action,end_substeps,fault,whole_swim_min_mm\n";
    advance(sampled, 9, gait, motor); // Both reference traces start with this 8 mm/s request.
    row(path, sampled, 0, 9);
    for (int slot = 1; slot < 149 && !sampled.fault; ++slot) {
        auto branch = sampled;
        const int original = choice(sampled, actor, slot, false);
        const int first = choice(branch, actor, slot, true);
        for (int k = slot; k < 149 && !branch.fault; ++k)
            advance(branch, k == slot ? first : choice(branch, actor, k, true), gait, motor);
        auto delta = tail::turn_course(sampled.motor.navigation.motion, sampled.pose.com_m, tail::steering_history_controls);
        const double speed = 1000. * std::hypot(delta.x,delta.z) / (tail::motor_control_s * tail::steering_history_controls);
        forks << slot << ',' << sampled.accepted_substeps << ','
              << 1000. * tail::shoreline_clearance_m(larger_pond, sampled.motor.navigation.motion.body, sampled.pose)
              << ',' << 1000. * sampled.min_gap_m << ',' << speed << ',' << original << ',' << first << ','
              << branch.accepted_substeps << ',' << branch.fault << ',' << 1000. * branch.min_gap_m << '\n';
        advance(sampled, original, gait, motor);
        row(path, sampled, slot, original);
    }
}

void speed_rate_forks(const nav::World& prefix, Actor& actor, const float* gait, const float* motor, const fs::path& dir) {
    if (!nav::ready(prefix) || prefix.motor.navigation.motion.controls != 120 || prefix.accepted_substeps != 1920)
        throw std::runtime_error("Expected a complete 2.4 s decision state");
    for (int action : {5, 9, 10, 14}) { // 8 and 12 mm/s, each at -8 and +8 deg/s.
        auto branch = prefix;
        std::ofstream out(dir / ("action-" + std::to_string(action) + ".csv"));
        out.exceptions(std::ios::badbit | std::ios::failbit);
        out << std::setprecision(12) << "slot,action,accepted_substeps,fault,x,y,z,min_bound_mm,shore_gap_mm\n";
        row(out, branch, 1, prefix.last_action);
        for (int slot = 2; slot < 149 && !branch.fault; ++slot) {
            const int request = slot == 2 ? action : choice(branch, actor, slot, true);
            advance(branch, request, gait, motor);
            row(out, branch, slot, request);
        }
    }
}

int main(int argc, char** argv) { try {
    const bool run_sweep = argc == 7 && std::string(argv[6]) == "--greedy-handoffs";
    const bool speed_rate = argc == 7 && std::string(argv[6]) == "--speed-rate-forks";
    const bool captured = argc == 7 && std::string(argv[6]) == "--captured-speed-rate-forks";
    if (!run_sweep && !speed_rate && !captured && argc != 6)
        throw std::runtime_error("Expected gait motor actor saved-world new-directory [--greedy-handoffs|--speed-rate-forks|--captured-speed-rate-forks]");
    const auto gait = tail::read_navigation_weights(argv[1], tail::NavigationMode::Gait);
    auto model = tail::steering::read_model(argv[2]);
    model.weights.insert(model.weights.end(), model.frozen_skip.begin(), model.frozen_skip.end());
    Actor actor(nav::actor_spec());
    actor.params() = nav::read_weights(argv[3]);
    auto bytes = cp::read(argv[4]);
    cp::Reader reader{bytes};
    if (reader.value<uint32_t>() != 1) throw std::runtime_error("Unknown state format");
    auto common = reader.value<nav::World>();
    reader.finish();
    if (!nav::ready(common) || common.motor.navigation.motion.controls != (captured ? 120 : 40))
        throw std::runtime_error("Wrong fork control");
    const fs::path dir = argv[5];
    if (!fs::create_directory(dir)) throw std::runtime_error("Evidence directory exists");
    tail::dual_forecast::host_map(larger_pond);
    if (speed_rate || captured) {
        if (speed_rate) {
            advance(common, 9, gait.data(), model.weights.data());
            advance(common, choice(common, actor, 1, false), gait.data(), model.weights.data());
            if (common.last_action != 13) throw std::runtime_error("Original prefix mismatch");
        }
        speed_rate_forks(common, actor, gait.data(), model.weights.data(), dir);
        return 0;
    }
    if (run_sweep) {
        sweep(common, actor, gait.data(), model.weights.data(), dir);
        return 0;
    }
    constexpr int end_slot = 149; // 0.8 s warmup plus 149 requests = 120 s.
    for (int t = 0; t < end_slot; ++t) {
        const int g = t ? choice(common, actor, t, true) : 9;
        const int s = t ? choice(common, actor, t, false) : 9;
        if (s == g) {
            advance(common, g, gait.data(), model.weights.data());
            if (common.fault) throw std::runtime_error("Fault before divergence");
            continue;
        }
        cp::Writer fork;
        fork.value<uint32_t>(1);
        fork.value(common);
        cp::write_atomic((dir / "shared-state.bin").string(), fork.data);
        for (bool greedy : {true, false}) for (bool swap : {false, true}) {
            const auto payload = cp::read((dir / "shared-state.bin").string());
            if (payload != fork.data) throw std::runtime_error("Fork state mismatch");
            cp::Reader branch{payload};
            branch.value<uint32_t>();
            auto w = branch.value<nav::World>();
            branch.finish();
            const std::string name = greedy ? "greedy" : "sampled";
            std::ofstream out(dir / (name + (swap ? "-swap.csv" : "-control.csv")));
            out.exceptions(std::ios::failbit | std::ios::badbit);
            out << std::setprecision(12) << "slot,action,accepted_substeps,fault,x,y,z,min_bound_mm,shore_gap_mm\n";
            row(out, w, t-1, w.last_action);
            for (int k = t; k < end_slot && !w.fault; ++k) {
                int a = choice(w, actor, k, greedy);
                if (k == t && swap) a = greedy ? s : g;
                advance(w, a, gait.data(), model.weights.data());
                row(out, w, k, a);
            }
        }
        std::cout << "First disagreement at slot " << t << ", greedy " << g << ", sampled " << s << '\n';
        return 0;
    }
    throw std::runtime_error("No disagreement");
} catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; } }

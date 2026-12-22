// Browser-only adapter for the single autonomous swim in flexible_tail_live.cpp.
#include "habitat_config.h"
#include "nn/mlp_cpu.h"
#include "../pond-whole-pond/whole_pond.h"
#include <emscripten.h>
#include <random>

namespace tail = cudarl::flexible_tail;
namespace rc = tail::rate_chooser;
namespace wp = tail::whole_pond;
namespace {
rc::World pond{};
wp::Stale memory{};
cudarl::nn::CpuMlp<float> chooser{wp::actor_spec()};
std::vector<float> gait, motor;
std::mt19937 rng{0x5eed0000u};
int last_action = -1;
float frame[31];

bool choose() {
    wp::stale_update(memory, larger_pond, pond.pose.com_m, pond.motor.navigation.motion.controls);
    float obs[wp::inputs], mirrored[wp::inputs], first[wp::actions], logits[wp::actions];
    wp::observe(pond, memory, larger_pond, obs);
    wp::mirror_inputs(obs, mirrored);
    chooser.forward(obs, 1);
    std::copy_n(chooser.output(), wp::actions, first);
    chooser.forward(mirrored, 1);
    wp::symmetric_logits(first, chooser.output(), logits);
    for (float x : logits) if (!std::isfinite(x)) return false;
    last_action = wp::sample_action(logits, rng);
    return wp::accept(pond, last_action);
}
}

extern "C" EMSCRIPTEN_KEEPALIVE int begin_swim() {
    bool symmetric = false;
    chooser.params() = wp::read_actor("/chooser", &symmetric);
    gait = tail::read_navigation_weights("/gait", tail::NavigationMode::Gait);
    auto model = tail::steering::read_model("/motor");
    auto starts = tail::read_navigation_worlds("/starts");
    if (!symmetric || starts.empty()) return 0;
    tail::fast::validate_frozen_gait(gait);
    tail::steering::validate_model(model);
    motor = std::move(model.weights);
    motor.insert(motor.end(), model.frozen_skip.begin(), model.frozen_skip.end());
    tail::steering::Config config{};
    config.study = tail::steering::Study::Rate;
    const auto com = tail::snapshot(starts.front().motion.body).com_m;
    rc::initialize(pond, starts.front(), {com.x, 0.f, com.z}, 0.f, model.kind, config);
    wp::stale_reset(memory);
    return !pond.fault;
}

// Preserve the native 80 ms action hold. The renderer only interpolates poses.
extern "C" EMSCRIPTEN_KEEPALIVE const float* swim_step() {
    if (pond.fault || (rc::ready(pond) && !choose())) return nullptr;
    auto step = rc::advance(pond, gait.data(), motor.data(), larger_pond, 4);
    if (step.fault || pond.fault) return nullptr;
    float* out = frame;
    auto point = [&](auto v) { *out++ = v.x; *out++ = v.y; *out++ = v.z; };
    point(pond.motor.navigation.motion.body.position * cudarl::physics::scale);
    for (auto v : pond.pose.spine_m) point(v);
    *out++ = pond.decision_count;
    *out++ = last_action;
    *out++ = step.accepted_substeps;
    *out++ = pond.min_gap_m;
    point(pond.pose.com_m);
    return frame;
}

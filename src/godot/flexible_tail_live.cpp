#include "flexible_tail_live.h"

#include "habitat_config.h"
#include "nn/mlp_cpu.h"
#include "rl/flexible_tail_yaw_offset.h"
#include "rl/flexible_tail_rate_chooser.h"
#include "../../tools/pond-whole-pond/whole_pond.h"
#ifdef CUDARL_FOOD
#include "../../tools/pond-food/food.h"
#include <godot_cpp/variant/packed_int32_array.hpp>
#endif

#include <godot_cpp/core/class_db.hpp>
#include <godot_cpp/variant/packed_vector3_array.hpp>
#include <godot_cpp/variant/quaternion.hpp>

#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>

namespace godot {
namespace {
namespace tail = cudarl::flexible_tail;
namespace physics = cudarl::physics;
namespace nn = cudarl::nn;

constexpr int turn_controls = 600;
constexpr int minimum_onward_controls = 100;
constexpr float turn_radians = tail::pi / 12.f;
constexpr float reversal_deadband_rad_s = .02f;
constexpr float minimum_steering_speed_m_s = .006f;

Vector3 point(physics::V value) { return {value.x, value.y, value.z}; }

// Whole-pond chooser files start with their own magic ("WPND").
bool is_whole_pond_file(const std::string& path) {
    const auto bytes = cudarl::checkpoint::read(path);
    uint32_t magic = 0;
    if (bytes.size() >= sizeof magic) std::memcpy(&magic, bytes.data(), sizeof magic);
    return magic == tail::whole_pond::magic;
}

nn::MlpSpec gait_spec() {
    auto spec = tail::navigation_motor_spec();
    spec.activations.back() = nn::Activation::Identity;
    return spec;
}

// Debounced root-yaw crossings mark the same stroke phase on successive
// beats. The cue uses COM travel between the first and third crossings.
struct CourseTracker {
    struct Crossing {
        physics::V com{};
        double sample = 0;
    };
    std::array<Crossing, 3> positive{};
    Crossing candidate{};
    physics::V previous_com{};
    float previous_rate = 0;
    int previous_sample = -1;
    int confirmed_direction = 0;
    bool positive_candidate = false;

    void observe(float rate, int sample, physics::V com) {
        if (sample <= previous_sample) return;
        if (previous_sample >= 0 && previous_rate <= 0.f && rate > 0.f) {
            const float fraction = -previous_rate / (rate - previous_rate);
            candidate = {previous_com + (com - previous_com) * fraction,
                previous_sample + double(fraction) * (sample - previous_sample)};
            positive_candidate = true;
        }
        const int direction = rate > reversal_deadband_rad_s ? 1 :
                              rate < -reversal_deadband_rad_s ? -1 : 0;
        if (direction != 0) {
            if (confirmed_direction < 0 && direction > 0 && positive_candidate) {
                positive[0] = positive[1];
                positive[1] = positive[2];
                positive[2] = candidate;
            }
            if (direction != confirmed_direction) positive_candidate = false;
            confirmed_direction = direction;
        }
        previous_rate = rate;
        previous_sample = sample;
        previous_com = com;
    }

    physics::V course(int onward_control) const {
        if (!(positive[1].sample > positive[0].sample) ||
            !(positive[0].sample > 0) ||
            positive[0].sample < double(onward_control) * tail::turn_substeps_per_control) return {};
        auto travel = positive[2].com - positive[0].com;
        travel.y = 0;
        const float distance = physics::norm(travel);
        const double seconds = (positive[2].sample - positive[0].sample) * tail::motor_substep_s;
        if (distance < minimum_steering_speed_m_s * seconds) return {};
        return travel / distance;
    }
};

const char* motion_label(tail::Choice choice) {
    if (choice == tail::Choice::TurnLeft) return "turn_left";
    if (choice == tail::Choice::TurnRight) return "turn_right";
    return "swim";
}
} // namespace

struct FlexibleTailLive::Impl {
    nn::CpuMlp<float> gait{gait_spec()};
    nn::CpuMlp<float> steering{tail::yaw_offset_spec()};
    tail::NavigationWorld start{}, world{};
    tail::Snapshot pose{};
    physics::V render_position{};
    physics::Q render_orientation{};
    CourseTracker tracker{};
    float targets[tail::motor_outputs]{};
    float applied_offset = 0;
    float clearance_m = 0;
    float rolling_speed_mm_s = 0;
    int accepted_substeps = 0;
    int onward_start = 0;
    int queued_direction = 0;
    int turn_count = 0;
    int fault = 0;
    bool loaded = false;
    bool autonomous = false;
    int distant_feedback = 0;
    bool whole_pond = false; // whole-pond chooser: its own senses; samples its trained policy
    bool symmetric = false; // version-5 whole-pond chooser: averaged with its mirror image
    float choice_probabilities[16]{}; // whole-pond chooser: its policy at the latest decision (display only)
    int last_choice = -1;
    mutable int bank_distance_decision = -1; // display cache for snapshot()
    mutable float bank_distance_m = .3f;
#ifdef CUDARL_WHOLE_POND_STALE
    std::unique_ptr<tail::whole_pond::Stale> stale = std::make_unique<tail::whole_pond::Stale>(); // visit memory (version 4/5)
    bool stale_started = false;
#endif
#ifdef CUDARL_FOOD
    bool food_mode = false; // food chooser: whole-pond senses plus pellet senses and hunger
    uint32_t policy_version = 0;
    std::unique_ptr<nn::CpuMlp<float>> food_circuit;
    tail::food::Pellets pellets{};
    std::vector<int> eaten;
    int eaten_total = 0;
#endif
    uint32_t resets = 0;
    std::mt19937 rng;
    std::unique_ptr<nn::CpuMlp<float>> chooser;
    tail::rate_chooser::World pond{};
    tail::steering::Kind motor_kind = tail::steering::Kind::ProgramNonlinear;
    std::vector<float> fitted, packed_motor;
    std::string error;

    void observe(const tail::Snapshot& accepted_pose, int sample) {
        const auto& body = world.motion.body;
        pose = accepted_pose;
        render_position = body.position * physics::scale;
        render_orientation = body.orientation;
        tracker.observe(body.velocity[6], sample, pose.com_m);
    }

    void issue_queued_turn() {
        const int controls = world.motion.controls;
        const auto active = world.legs[world.active_leg];
        if (!queued_direction || active.choice != tail::Choice::Swim ||
            controls - onward_start < minimum_onward_controls) return;
        const auto approach = tracker.course(onward_start);
        if (physics::norm(approach) < .5f) return;

        // Keep the same native world, joints, actuator targets, trim, and
        // course history. Only the held user movement request changes.
        const auto heading = physics::axis_rotation({0, 1, 0},
            turn_radians * float(queued_direction)).rotate(approach);
        const auto choice = queued_direction > 0 ? tail::Choice::TurnLeft : tail::Choice::TurnRight;
        const auto goal = physics::V{pose.com_m.x, active.goal_m.y, pose.com_m.z};
        onward_start = controls + turn_controls;
        world.legs[0] = {goal, heading, onward_start, choice};
        world.legs[1] = {goal, heading, std::numeric_limits<int>::max(), tail::Choice::Swim};
        world.leg_count = 2;
        world.active_leg = 0;
        queued_direction = 0;
        ++turn_count;
        tail::prepare_navigation(world);
    }
};

FlexibleTailLive::FlexibleTailLive() : impl_(std::make_unique<Impl>()) {}
FlexibleTailLive::~FlexibleTailLive() = default;

void FlexibleTailLive::_bind_methods() {
    ClassDB::bind_method(D_METHOD("load_motor", "gait_path", "offset_path", "starts_path"), &FlexibleTailLive::load_motor);
    ClassDB::bind_method(D_METHOD("load_autonomous", "gait_path", "motor_path", "chooser_path", "starts_path"), &FlexibleTailLive::load_autonomous);
    ClassDB::bind_method(D_METHOD("snapshot"), &FlexibleTailLive::snapshot);
    ClassDB::bind_method(D_METHOD("step_control"), &FlexibleTailLive::step_control);
    ClassDB::bind_method(D_METHOD("request_turn", "direction"), &FlexibleTailLive::request_turn);
    ClassDB::bind_method(D_METHOD("reset"), &FlexibleTailLive::reset);
    ClassDB::bind_method(D_METHOD("get_error"), &FlexibleTailLive::get_error);
#ifdef CUDARL_FOOD
    ClassDB::bind_method(D_METHOD("load_food", "gait_path", "motor_path", "chooser_path", "starts_path"), &FlexibleTailLive::load_food);
    ClassDB::bind_method(D_METHOD("reload_chooser", "chooser_path"), &FlexibleTailLive::reload_chooser);
    ClassDB::bind_method(D_METHOD("set_pellets", "positions", "ids", "rest_depths"), &FlexibleTailLive::set_pellets);
    ClassDB::bind_method(D_METHOD("pellet_rest_depth", "x_m", "z_m", "u"), &FlexibleTailLive::pellet_rest_depth);
    ClassDB::bind_method(D_METHOD("take_eaten"), &FlexibleTailLive::take_eaten);
    ClassDB::bind_method(D_METHOD("can_place_pellet", "x_m", "z_m"), &FlexibleTailLive::can_place_pellet);
#endif
}

bool FlexibleTailLive::load_motor(const String& gait_path, const String& offset_path, const String& starts_path) {
    auto& state = *impl_;
    state.loaded = false;
    state.autonomous = false;
    try {
        auto gait = tail::read_navigation_weights(gait_path.utf8().get_data(), tail::NavigationMode::Gait);
        auto offset = tail::read_yaw_offset_weights(offset_path.utf8().get_data());
        const auto starts = tail::read_navigation_worlds(starts_path.utf8().get_data());
        const auto& start = starts.front();
        const auto pose = tail::snapshot(start.motion.body);
        if (starts.size() != 12 || start.leg_count != 1 || start.legs[0].choice != tail::Choice::Swim ||
            physics::norm(pose.com_velocity_m_s) >= .001f ||
            !(tail::submerged_gap_m(larger_pond, start.motion.body, pose) > 0)) {
            throw std::runtime_error("The qualified straight-swim start could not be loaded.");
        }
        state.gait.params() = std::move(gait);
        state.steering.params() = std::move(offset);
        state.start = start;
        state.loaded = true;
        return reset();
    } catch (const std::exception& error) {
        state.error = error.what();
        return false;
    }
}

bool FlexibleTailLive::load_autonomous(const String& gait_path, const String& motor_path,
    const String& chooser_path, const String& starts_path) {
    auto& state = *impl_; state.loaded = false;
    try {
        auto fitted = tail::read_navigation_weights(gait_path.utf8().get_data(), tail::NavigationMode::Gait);
        auto motor = tail::steering::read_model(motor_path.utf8().get_data());
        const std::string chooser_file = chooser_path.utf8().get_data();
        state.whole_pond = is_whole_pond_file(chooser_file);
        state.distant_feedback = 0;
        state.symmetric = false;
        auto policy = state.whole_pond ? tail::whole_pond::read_actor(chooser_file, &state.symmetric)
            : tail::rate_chooser::read_weights(chooser_file, &state.distant_feedback);
        if(state.distant_feedback&&!tail::distant::geometry_matches(larger_pond))
            throw std::runtime_error("Distant coverage map does not match pond geometry.");
        const auto starts = tail::read_navigation_worlds(starts_path.utf8().get_data());
        tail::fast::validate_frozen_gait(fitted); tail::steering::validate_model(motor);
        if (starts.size() != 12 || motor.material != tail::Material::Baseline)
            throw std::runtime_error("Qualified pond model/start binding differs.");
        state.chooser = std::make_unique<nn::CpuMlp<float>>(state.whole_pond ? tail::whole_pond::actor_spec() : tail::rate_chooser::actor_spec());
        state.chooser->params() = std::move(policy);
        state.fitted = std::move(fitted); state.packed_motor = motor.weights;
        state.packed_motor.insert(state.packed_motor.end(), motor.frozen_skip.begin(), motor.frozen_skip.end());
        state.motor_kind = motor.kind; state.start = starts.front();
        state.autonomous = true; state.loaded = true;
        return reset();
    } catch (const std::exception& error) { state.error = error.what(); return false; }
}

#ifdef CUDARL_FOOD
// The food chooser: a food actor file, or a mirror-symmetric whole-pond actor
// with zero food columns (policy version 0, the creature before any learning).
bool FlexibleTailLive::load_food(const String& gait_path, const String& motor_path,
    const String& chooser_path, const String& starts_path) {
    auto& state = *impl_; state.loaded = false;
    try {
        auto fitted = tail::read_navigation_weights(gait_path.utf8().get_data(), tail::NavigationMode::Gait);
        auto motor = tail::steering::read_model(motor_path.utf8().get_data());
        auto policy = tail::food::read_actor(chooser_path.utf8().get_data());
        const auto starts = tail::read_navigation_worlds(starts_path.utf8().get_data());
        tail::fast::validate_frozen_gait(fitted); tail::steering::validate_model(motor);
        if (starts.size() != 12 || motor.material != tail::Material::Baseline)
            throw std::runtime_error("Qualified pond model/start binding differs.");
        state.chooser = std::make_unique<nn::CpuMlp<float>>(tail::whole_pond::actor_spec());
        state.food_circuit = std::make_unique<nn::CpuMlp<float>>(tail::food::module_spec());
        state.chooser->params() = std::move(policy.base);
        state.food_circuit->params() = std::move(policy.module);
        state.policy_version = policy.policy_version;
        state.fitted = std::move(fitted); state.packed_motor = motor.weights;
        state.packed_motor.insert(state.packed_motor.end(), motor.frozen_skip.begin(), motor.frozen_skip.end());
        state.motor_kind = motor.kind; state.start = starts.front();
        state.whole_pond = true; state.symmetric = true; state.food_mode = true; state.distant_feedback = 0;
        state.autonomous = true; state.loaded = true;
        return reset();
    } catch (const std::exception& error) { state.error = error.what(); return false; }
}

// Swap in newly learned chooser weights; the body, motor and memory continue
// unchanged. Returns the new policy version, or -1 (old weights kept).
int FlexibleTailLive::reload_chooser(const String& chooser_path) {
    auto& state = *impl_;
    if (!state.loaded || !state.food_mode) return -1;
    try {
        auto policy = tail::food::read_actor(chooser_path.utf8().get_data());
        state.chooser->params() = std::move(policy.base);
        state.food_circuit->params() = std::move(policy.module);
        state.policy_version = policy.policy_version;
        return int(policy.policy_version);
    } catch (const std::exception& error) { state.error = error.what(); return -1; }
}

// The pellets now in the pond: where each is and the depth it sinks to. The
// native step sinks them; snapshot() reports where they are.
void FlexibleTailLive::set_pellets(const PackedVector3Array& positions, const PackedInt32Array& ids, const PackedFloat32Array& rest_depths) {
    auto& f = impl_->pellets;
    f.count = 0;
    for (int64_t i = 0; i < positions.size() && i < ids.size() && i < rest_depths.size() && f.count < tail::food::max_pellets; ++i) {
        const auto v = positions[i];
        f.items[f.count++] = {{float(v.x), float(v.y), float(v.z)}, int(ids[i]), std::fmin(float(rest_depths[i]), float(v.y))};
    }
}

// A resting depth for a pellet dropped at (x, z): u in [0, 1) from just under the surface to the bed.
double FlexibleTailLive::pellet_rest_depth(double x_m, double z_m, double u) const {
    return tail::food::rest_depth(larger_pond, float(x_m), float(z_m), float(u));
}

// Open water with room around it (the same test the practice copies use).
bool FlexibleTailLive::can_place_pellet(double x_m, double z_m) const {
    return tail::food::pellet_place_ok(larger_pond, float(x_m), float(z_m));
}

PackedInt32Array FlexibleTailLive::take_eaten() {
    PackedInt32Array out;
    for (int id : impl_->eaten) out.append(id);
    impl_->eaten.clear();
    return out;
}
#endif

bool FlexibleTailLive::reset() {
    auto& state = *impl_;
    if (!state.loaded) return false;
    if (state.autonomous) {
        tail::steering::Config config{}; config.study = tail::steering::Study::Rate;
        const auto original_com = tail::snapshot(state.start.motion.body).com_m;
        tail::rate_chooser::initialize(state.pond, state.start, {original_com.x, 0.f, original_com.z}, 0.f, state.motor_kind, config);
        // A fixed, restart-numbered stream, so each Restart can be replayed offline.
        state.rng.seed(0x5eed0000u + state.resets++);
#ifdef CUDARL_WHOLE_POND_STALE
        state.stale_started = false; // the memory starts at the first decision, as in the evaluator
#endif
        state.pose = state.pond.pose;
        const auto& body = state.pond.motor.navigation.motion.body;
        state.render_position = body.position * physics::scale; state.render_orientation = body.orientation;
        state.accepted_substeps = 0; state.fault = state.pond.fault;
        state.clearance_m = float(tail::submerged_gap_m(larger_pond, body, state.pose));
        state.rolling_speed_mm_s = 0; state.queued_direction = 0; state.error.clear();
#ifdef CUDARL_FOOD
        state.pellets.energy = .6f; state.eaten.clear();
#endif
        return state.fault == 0;
    }
    state.world = state.start;
    state.world.legs[0].end_control = std::numeric_limits<int>::max();
    tail::prepare_navigation(state.world);
    state.tracker = {};
    state.applied_offset = 0;
    state.rolling_speed_mm_s = 0;
    state.accepted_substeps = 0;
    state.onward_start = 0;
    state.queued_direction = 0;
    state.turn_count = 0;
    state.fault = 0;
    state.error.clear();
    for (int axis = 0; axis < tail::motor_outputs; ++axis) {
        state.targets[axis] = state.world.motion.last_targets[axis];
    }
    const auto& body = state.world.motion.body;
    state.observe(tail::snapshot(body), 0);
    state.clearance_m = float(tail::submerged_gap_m(larger_pond, body, state.pose));
    return true;
}

bool FlexibleTailLive::request_turn(int direction) {
    auto& state = *impl_;
    if (!state.loaded || state.autonomous || state.fault || state.queued_direction || (direction != 1 && direction != -1)) return false;
    state.queued_direction = direction;
    return true;
}

bool FlexibleTailLive::step_control() {
    auto& state = *impl_;
    if (!state.loaded || state.fault) return false;
    if (state.autonomous) {
        if (tail::rate_chooser::ready(state.pond)) {
            float symmetric_logits[tail::whole_pond::actions]{};
            if (state.whole_pond) {
                float obs[tail::whole_pond::inputs];
#ifdef CUDARL_WHOLE_POND_STALE
                if (!state.stale_started) { tail::whole_pond::stale_reset(*state.stale); state.stale_started = true; }
                tail::whole_pond::stale_update(*state.stale, larger_pond, state.pond.pose.com_m, state.pond.motor.navigation.motion.controls);
#ifdef CUDARL_FOOD
                if (state.food_mode) {
                    float full[tail::food::inputs], mirrored[tail::food::inputs], f[tail::whole_pond::actions];
                    tail::whole_pond::observe(state.pond, *state.stale, larger_pond, obs);
                    std::copy(obs, obs + tail::whole_pond::inputs, full);
                    tail::food::observe_food(state.pond, state.pellets, full + tail::whole_pond::inputs);
                    // Swimming chooser plus the food circuit, averaged with the mirror image.
                    float g[tail::whole_pond::actions], circuit_in[tail::food::module_inputs];
                    const auto logits_of = [&](const float* x, float* out) {
                        state.chooser->forward(x, 1);
                        std::copy(state.chooser->output(), state.chooser->output() + tail::whole_pond::actions, out);
                        tail::food::module_input(x, circuit_in);
                        state.food_circuit->forward(circuit_in, 1);
                        for (int a = 0; a < tail::whole_pond::actions; ++a) out[a] += tail::food::module_gain * state.food_circuit->output()[a];
                    };
                    tail::food::mirror_inputs(full, mirrored);
                    logits_of(full, f); logits_of(mirrored, g);
                    tail::whole_pond::symmetric_logits(f, g, symmetric_logits);
                } else
#endif
                {
                tail::whole_pond::observe(state.pond, *state.stale, larger_pond, obs);
                state.chooser->forward(obs, 1);
                if (state.symmetric) {
                    float f[tail::whole_pond::actions], mirrored[tail::whole_pond::inputs];
                    std::copy(state.chooser->output(), state.chooser->output() + tail::whole_pond::actions, f);
                    tail::whole_pond::mirror_inputs(obs, mirrored); state.chooser->forward(mirrored, 1);
                    tail::whole_pond::symmetric_logits(f, state.chooser->output(), symmetric_logits);
                }
                }
#else
                tail::whole_pond::observe(state.pond, larger_pond, obs);
                state.chooser->forward(obs, 1);
#endif
            } else {
                float obs[tail::rate_chooser::inputs];
                tail::rate_chooser::observe(state.pond, larger_pond, obs,state.distant_feedback);
                state.chooser->forward(obs, 1);
            }
            const float* logits = state.symmetric ? symmetric_logits : state.chooser->output();
            int choice = 0;
            const int action_count = state.whole_pond ? tail::whole_pond::actions : tail::rate_chooser::actions;
            for (int i = 0; i < action_count; ++i) {
                if (!physics::finite_number(logits[i])) {state.fault = 3; state.error = "Saved chooser returned invalid output."; return false;}
                if (logits[i] > logits[choice]) choice = i;
            }
            if (state.whole_pond) {
                // The same softmax the sampler draws from, kept for the panel (no effect on the draw).
                double p[tail::whole_pond::actions], total = 0;
                for (int i = 0; i < tail::whole_pond::actions; ++i) total += p[i] = std::exp(double(logits[i] - logits[choice]));
                for (int i = 0; i < tail::whole_pond::actions; ++i) state.choice_probabilities[i] = float(p[i] / total);
                choice = tail::whole_pond::sample_action(logits, state.rng);
            }
            state.last_choice = choice;
            if (!(state.whole_pond ? tail::whole_pond::accept(state.pond, choice) : tail::rate_chooser::accept(state.pond, choice))) {state.fault = 6; state.error = "Native chooser rejected a request."; return false;}
        }
        // Exactly the evaluator's80ms held motor-action cadence. Changing the
        // renderer's frame rate must never resample the motor at20ms instead.
#ifdef CUDARL_FOOD
        const auto head_before = tail::food::head_m(state.pond);
#endif
        const auto step = tail::rate_chooser::advance(state.pond, state.fitted.data(), state.packed_motor.data(), larger_pond, 4);
#ifdef CUDARL_FOOD
        if (state.food_mode && !step.fault) {
            // The head swept from head_before to here; any pellet it passed within
            // eat_radius_m of is eaten. Energy runs down with time.
            int ids[tail::food::max_pellets], n = 0;
            tail::food::eat(state.pellets, head_before, tail::food::head_m(state.pond), ids, &n);
            for (int k = 0; k < n; ++k) state.eaten.push_back(ids[k]);
            state.eaten_total += n;
            state.pellets.energy = std::fmax(0.f, state.pellets.energy - tail::food::energy_drain_per_s * 4 * tail::motor_control_s);
            tail::food::sink(state.pellets, 4 * tail::motor_control_s);
        }
#endif
        state.accepted_substeps += step.accepted_substeps; state.fault = step.fault;
        state.pose = state.pond.pose;
        const auto& body = state.pond.motor.navigation.motion.body;
        state.render_position = body.position * physics::scale; state.render_orientation = body.orientation;
        state.clearance_m = state.pond.min_gap_m;
        state.rolling_speed_mm_s = 1000.f * physics::norm(tail::fast::feedback_sample(state.pond.motor).velocity_m_s);
        if (state.fault) {state.error = "The native whole-body clearance or physics guard stopped the swimmer."; return false;}
        return true;
    }
    auto& world = state.world;
    const int controls = world.motion.controls;
    if (state.accepted_substeps >= std::numeric_limits<int>::max() - tail::turn_substeps_per_control) {
        state.fault = 4;
        state.error = "The native sample clock has reached its supported range.";
        return false;
    }
    tail::prepare_navigation(world);
    if (controls % tail::launch_action_controls == 0) {
        state.issue_queued_turn();
        float gait_observation[tail::navigation_inputs], offset_observation[tail::navigation_inputs];
        tail::observe_gait(world, gait_observation);
        tail::observe_yaw_offset(world, state.applied_offset, offset_observation);
        state.gait.forward(gait_observation, 1);
        state.steering.forward(offset_observation, 1);
        const float offset = state.steering.output()[0];
        const auto* gait = state.gait.output();
        if (!physics::finite_number(offset) || !physics::finite_number(gait[0]) || !physics::finite_number(gait[1])) {
            state.fault = 3;
            state.error = "The saved motor returned a non-finite actuator request.";
            return false;
        }
        tail::decode_yaw_offset(world, gait, offset, state.applied_offset, state.targets);
    }
    int sample = state.accepted_substeps;
    const auto result = tail::step_turn_control(world.motion, state.targets, larger_pond,
        [&](const tail::Snapshot& pose) { state.observe(pose, sample++); });
    state.accepted_substeps += result.accepted_substeps;
    state.clearance_m = result.min_gap_m;
    state.fault = result.fault;
    if (state.fault) {
        if (state.fault == 2 && state.clearance_m <= -.99f) {
            state.error = "The native guard could not certify whole-body clearance here.";
        } else if (state.fault == 2) {
            state.error = "The native whole-body clearance bound reached zero.";
        } else {
            state.error = "The native physics stopped after a numerical check failed.";
        }
        state.queued_direction = 0;
        return false;
    }
    const auto travelled = tail::turn_course(world.motion, state.pose.com_m, tail::steering_history_controls);
    state.rolling_speed_mm_s = 1000.f * physics::norm(travelled) /
        (tail::steering_history_controls * tail::motor_control_s);
    return true;
}

Dictionary FlexibleTailLive::snapshot() const {
    const auto& state = *impl_;
    Dictionary snapshot;
    if (!state.loaded) return snapshot;
    const auto& body_rotation = state.render_orientation;
    const auto& pose = state.pose;
    PackedVector3Array spine;
    for (const auto position : pose.spine_m) spine.append(point(position));
    snapshot["time_s"] = double(state.accepted_substeps) * tail::motor_substep_s;
    snapshot["body_position_m"] = point(state.render_position);
    snapshot["body_quaternion"] = Quaternion(body_rotation.x, body_rotation.y, body_rotation.z, body_rotation.w);
    snapshot["spine_m"] = spine;
    snapshot["com_m"] = point(pose.com_m);
    snapshot["com_velocity_m_s"] = point(pose.com_velocity_m_s);
    snapshot["rolling_speed_mm_s"] = state.rolling_speed_mm_s;
    snapshot["tilt_deg"] = pose.tilt_deg;
    const auto& motion = state.autonomous ? state.pond.motor.navigation.motion : state.world.motion;
    snapshot["depth_error_mm"] = 1000.f * std::fabs(motion.request.origin_m.y - pose.com_m.y);
    snapshot["clearance_mm"] = state.clearance_m > -.99f ? Variant(1000.f * state.clearance_m) : Variant{};
    snapshot["heading"] = point(motion.request.heading);
    const float rate = state.autonomous ? state.pond.config.desired_course_rate_rad_s : 0.f;
    snapshot["motion"] = state.autonomous ? (rate > 0 ? "turn_left" : rate < 0 ? "turn_right" : "swim") : motion_label(motion.request.choice);
    snapshot["autonomous"] = state.autonomous;
    snapshot["control_s"] = state.autonomous ? .08 : .02;
    snapshot["requested_rate_deg_s"] = rate * 180.f / tail::pi;
    snapshot["requested_speed_mm_s"] = state.autonomous ? state.pond.config.target_speed_m_s * 1000.f : 8.f;
    snapshot["visited_cells"] = state.autonomous ? state.pond.visits : 0;
    snapshot["chooser_decisions"] = state.autonomous ? state.pond.decision_count : 0;
    snapshot["queued_direction"] = state.queued_direction;
    snapshot["fault"] = state.fault;
    snapshot["turn_count"] = state.autonomous ? state.pond.turns : state.turn_count;
#ifdef CUDARL_FOOD
    snapshot["food_mode"] = state.food_mode;
    snapshot["energy"] = state.pellets.energy;
    snapshot["policy_version"] = int(state.policy_version);
    snapshot["pellets_eaten"] = state.eaten_total;
    snapshot["head_m"] = point(tail::food::head_m(state.pond));
    PackedVector3Array pellet_positions; PackedInt32Array pellet_ids;
    for (int i = 0; i < state.pellets.count; ++i) { pellet_positions.append(point(state.pellets.items[i].p)); pellet_ids.append(state.pellets.items[i].id); }
    snapshot["pellet_positions"] = pellet_positions;
    snapshot["pellet_ids"] = pellet_ids;
#endif
    if (state.autonomous && state.whole_pond) {
        PackedFloat32Array probabilities;
        for (int i = 0; i < tail::whole_pond::actions; ++i) probabilities.append(state.choice_probabilities[i]);
        snapshot["choice_probabilities"] = probabilities;
        snapshot["last_choice"] = state.last_choice;
        // Display only: horizontal distance from the centre of mass to the nearest point,
        // in 16 directions out to 30 cm, where the bed rises above the body's underside.
        // Recomputed once per chooser decision (0.8 s), coarse to fine, to stay cheap.
        if (state.bank_distance_decision != state.pond.decision_count) {
            state.bank_distance_decision = state.pond.decision_count;
            const float bottom = pose.com_m.y - .011f;
            float nearest = .3f;
            for (int k = 0; k < 16; ++k) {
                const float a = k * (2.f * tail::pi / 16.f);
                const physics::V d{std::cos(a), 0.f, std::sin(a)};
                float r = .02f;
                for (; r < nearest; r += .02f)
                    if (tail::whole_pond::bed_room(larger_pond, bottom, pose.com_m + d * r) <= 0.f) break;
                if (r >= nearest) continue;
                float lo = r - .02f; // refine within the last 2 cm step
                for (int i = 0; i < 4; ++i) {
                    const float mid = .5f * (lo + r);
                    if (tail::whole_pond::bed_room(larger_pond, bottom, pose.com_m + d * mid) <= 0.f) r = mid; else lo = mid;
                }
                nearest = r;
            }
            state.bank_distance_m = nearest;
        }
        snapshot["bank_distance_mm"] = 1000.f * state.bank_distance_m;
    }
    return snapshot;
}

String FlexibleTailLive::get_error() const { return String::utf8(impl_->error.c_str()); }
} // namespace godot


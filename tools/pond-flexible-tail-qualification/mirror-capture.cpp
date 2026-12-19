#define main archived_rate_evaluator_main
#include "../pond-flexible-tail-chooser/rate-evaluate.cpp"
#undef main

#include "../pond-mirror-check/mirror.h"

namespace mirror_capture {
namespace reflected_state {
namespace p = cudarl::physics;
using namespace cudarl::flexible_tail;

V polar(V value) { return {value.x, value.y, -value.z}; }

NavigationWorld apply(const NavigationWorld& source) {
    NavigationWorld result = source;
    auto& motion = result.motion;
    motion.body = mirror::reflected(motion.body);
    motion.request.origin_m = polar(motion.request.origin_m);
    motion.request.heading = polar(motion.request.heading);
    motion.request.terminal_velocity_m_s = polar(motion.request.terminal_velocity_m_s);
    for (auto& point : motion.history) point = polar(point);
    for (int j = 0; j < motor_outputs; ++j) motion.last_targets[j] *= mirror::joint_sign(j);
    motion.turn_radians *= -1.f;
    motion.entry_course = polar(motion.entry_course);
    for (auto& leg : result.legs) {
        leg.goal_m = polar(leg.goal_m);
        leg.heading = polar(leg.heading);
        if (leg.choice == Choice::TurnLeft) leg.choice = Choice::TurnRight;
        else if (leg.choice == Choice::TurnRight) leg.choice = Choice::TurnLeft;
    }
    return result;
}
} // namespace reflected_state

using namespace cudarl::flexible_tail;
namespace p = cudarl::physics;
namespace cp = cudarl::checkpoint;
namespace navchooser = cudarl::flexible_tail::rate_chooser;

void reflect_initialized(navchooser::World& w) {
    // Reflect the complete, initialized chooser state. Reflecting the fixture
    // before initialize() is insufficient because initialize() writes a
    // left-turn leg unconditionally.
    w.motor.navigation = reflected_state::apply(w.motor.navigation);
    w.motor.pose = tail::snapshot(w.motor.navigation.motion.body);
    w.motor.targets[0] *= mirror::joint_sign(0);
    w.motor.targets[1] *= mirror::joint_sign(1);
    w.motor.requested_angle_rad *= -1.f;
    w.motor.applied_offset *= -1.f;
    w.motor.beat_feedback.initialize(w.motor.navigation.motion);
    w.pose = w.motor.pose;
    w.entry_position.z *= -1.f;
    w.entry_cell = cudarl::flexible_tail::chooser::cell_index(w.entry_position);
    w.config.desired_course_rate_rad_s *= -1.f;
}

void reflect_observation(const float (&source)[navchooser::inputs], float (&out)[navchooser::inputs]) {
    float input[navchooser::inputs];
    for (int i = 0; i < navchooser::inputs; ++i) input[i] = source[i];
    // Bank: right, signed local course, left/right sectors reflect.
    for (int i = 0; i < 18; ++i) out[i] = input[i];
    out[3] = -input[3]; out[8] = input[10]; out[9] = input[11];
    out[10] = input[8]; out[11] = input[9]; out[17] = -input[17];
    for (int i = 18; i < 24; ++i) out[i] = input[i];
    out[18] = input[20]; out[19] = input[19]; out[20] = input[18];
    out[21] = input[23]; out[22] = input[22]; out[23] = input[21];
    for (int i = 24; i < 35; ++i) out[i] = input[i];
    out[25] = -input[25]; out[27] = -input[27]; out[28] = -input[28];
    out[30] = -input[30]; out[32] = input[34]; out[33] = input[33]; out[34] = input[32];
}

struct FixtureSpec { int phase; int direction; };
constexpr FixtureSpec specs[]{{8,-1},{8,1},{9,-1},{9,1}};
constexpr int horizon_seconds = 120;
constexpr uint64_t max_substeps = 768000;

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

V course(const navchooser::World& world, bool& reliable) {
    const auto sample = fast::feedback_sample(world.motor);
    V value = sample.velocity_m_s; value.y = 0.f;
    const float length = p::norm(value);
    reliable = sample.reliable && length > 1.e-5f && p::finite_number(length);
    return reliable ? value / length : V{};
}

double signed_degrees(V before, V after) {
    return std::atan2(double(p::cross(before, after).y), double(p::dot(before, after))) * 180. / tail::pi;
}

void motor_mean(const navchooser::World& world, const Models& models, float (&output)[3]) {
    float observation[navigation_inputs];
    fast::observe_program(world.motor, models.config, observation);
    const int count = models.motor.kind == steering::Kind::ProgramNonlinear ? 563 :
        models.motor.kind == steering::Kind::ProgramLinear ? 96 : 32;
    steering::infer(models.motor.kind, models.packed_motor.data(),
        models.motor.kind == steering::Kind::ProgramNonlinear ? models.packed_motor.data() + count : nullptr,
        observation, output);
    for (float value : output) require(p::finite_number(value), "Nonfinite frozen motor output");
}

int run(const Models& models, const fs::path& output, Clock::time_point begin) {
    require(models.starts.size() == 12, "Expected the twelve archived base states");
    require(models.distant_feedback == 2 && navchooser::inputs == 35 && navchooser::actions == 15,
        "Expected the installed appended-16 observation and action schema");
    require(!fs::exists(output), "Mirror capture output directory already exists");
    fs::create_directories(output);
    const auto deadline = begin + std::chrono::seconds(90);
    cudarl::nn::CpuMlp<float> actor(navchooser::actor_spec()); actor.params() = models.policy;

    std::ofstream decisions(output / "decisions.csv");
    std::ofstream episodes(output / "episodes.csv");
    decisions.exceptions(std::ios::failbit | std::ios::badbit);
    episodes.exceptions(std::ios::failbit | std::ios::badbit);
    decisions << std::setprecision(12);
    episodes << std::setprecision(12);
    decisions << "fixture,mirror,paired_id,control,time_s,com_x_m,com_y_m,com_z_m,course_x,course_z,course_valid,"
        << "speed_mm_s,clearance_mm,tilt_deg,depth_error_mm,previous_action,previous_requested_rate_deg_s,"
        << "previous_interval_s,previous_achieved_rate_deg_s,previous_rate_valid,previous_motor_yaw_mean,"
        << "previous_motor_amplitude_mean,previous_motor_frequency_mean,action_index,requested_speed_mm_s,"
        << "requested_rate_deg_s,optimizer_updates";
    for (int i = 0; i < navchooser::inputs; ++i) decisions << ",obs" << i;
    for (int i = 0; i < navchooser::actions; ++i) decisions << ",logit" << i;
    for (int i = 0; i < navchooser::actions; ++i) decisions << ",prob" << i;
    decisions << ",counterfactual_mirror_action,counterfactual_expected_action,counterfactual_action_match";
    for (int i = 0; i < navchooser::actions; ++i) decisions << ",counterfactual_logit" << i;
    for (int i = 0; i < navchooser::actions; ++i) decisions << ",counterfactual_prob" << i;
    decisions << '\n';
    episodes << "fixture,mirror,paired_id,depth_mm,simulated_s,decisions,attempted_substeps,accepted_substeps,"
        << "minimum_clearance_mm,peak_tilt_deg,peak_depth_error_mm,mean_speed_mm_s,final_x_m,final_z_m,fault,"
        << "stop_reason,initial_mirror_obs_max_error,initial_mirror_obs_max_feature,optimizer_updates\n";

    uint64_t total_attempted = 0, total_accepted = 0;
    const int depth = int(std::lround(-1000. * tail::snapshot(models.starts.at(8).motion.body).com_m.y));
    require(depth == 72 || depth == 75 || depth == 80, "Base fixture depth must be 72, 75 or 80 mm");
    int case_number = 0;
    for (const auto spec : specs) {
            const int paired_id = depth * 100 + spec.phase * 10 + (spec.direction > 0 ? 1 : 0);
            const std::string name = "d" + std::to_string(depth) + "_phase" + std::to_string(spec.phase) +
                "_north_tangent_" + (spec.direction > 0 ? "east" : "west");
            const auto fixture = close_shore_fixture(models, spec.phase, 1, spec.direction, name.c_str());
            const auto& source = models.starts.at(spec.phase);

            for (int mirrored = 0; mirrored < 2; ++mirrored) {
                if (Clock::now() >= deadline) throw std::runtime_error("Mirror capture exceeded 90-second wall cap");
                const std::string case_name = name + (mirrored ? "_mirror_south" : "_original_north");
                auto start = fixture;
                navchooser::World world{};
                navchooser::initialize(world, source, horizontal_place(start, source), yaw_offset(start, source),
                    models.motor.kind, models.config);
                if (mirrored) reflect_initialized(world);
                if (world.fault != navchooser::Healthy) {
                    const auto gap = 1000. * tail::submerged_gap_m(larger_pond,
                        world.motor.navigation.motion.body, world.pose);
                    throw std::runtime_error("Invalid initialized fixture " + case_name + " fault=" +
                        std::to_string(world.fault) + " controls=" +
                        std::to_string(world.motor.navigation.motion.controls) + " gap_mm=" + std::to_string(gap));
                }
                const double start_depth_mm = -1000. * world.pose.com_m.y;
                require(std::abs(start_depth_mm - depth) < .01, "Fixture depth differs from requested depth");
                const double start_gap_mm = 1000. * tail::submerged_gap_m(larger_pond,
                    world.motor.navigation.motion.body, world.pose);
                require(std::abs(start_gap_mm - 15.) < .02, "Fixture clearance differs from 15 mm registration");

                float initial_mirror_error = 0.f; int initial_mirror_feature = -1;
                if (mirrored) {
                    navchooser::World canonical{};
                    navchooser::initialize(canonical, source, horizontal_place(fixture, source), yaw_offset(fixture, source),
                        models.motor.kind, models.config);
                    float expected[navchooser::inputs], actual[navchooser::inputs];
                    navchooser::observe(canonical, larger_pond, expected, models.distant_feedback);
                    reflect_observation(expected, expected);
                    navchooser::observe(world, larger_pond, actual, models.distant_feedback);
                    float max_error = 0.f; int max_index = -1;
                    for (int i = 0; i < navchooser::inputs; ++i) {
                        const float error = std::abs(expected[i] - actual[i]);
                        if (error > max_error) { max_error = error; max_index = i; }
                    }
                    initial_mirror_error = max_error; initial_mirror_feature = max_index;
                }

                int decision_count = 0;
                double previous_time = -1.;
                int previous_action = -1;
                V previous_course{};
                bool previous_course_valid = false;
                double previous_motor_means[3]{};
                bool previous_motor_valid = false;
                double speed_sum = 0.;
                int speed_samples = 0;
                uint64_t attempted = 0, accepted = 0;
                double minimum_clearance_mm = start_gap_mm;
                const int target_controls = horizon_seconds * 50;
                while (world.motor.navigation.motion.controls < target_controls && !world.fault) {
                    if (Clock::now() >= deadline) throw std::runtime_error("Mirror capture exceeded 90-second wall cap");
                    if (!navchooser::ready(world)) {
                        const auto warmup = navchooser::advance(world, models.gait.data(), models.packed_motor.data(),
                            larger_pond, 4);
                        attempted += uint64_t(warmup.attempted_substeps);
                        accepted += uint64_t(warmup.accepted_substeps);
                        total_attempted += uint64_t(warmup.attempted_substeps);
                        total_accepted += uint64_t(warmup.accepted_substeps);
                        if (std::isfinite(world.min_gap_m))
                            minimum_clearance_mm = std::min(minimum_clearance_mm, 1000. * double(world.min_gap_m));
                        const auto warm_sample = fast::feedback_sample(world.motor);
                        if (warm_sample.reliable) { speed_sum += p::norm(warm_sample.velocity_m_s); ++speed_samples; }
                        if (total_attempted > max_substeps) throw std::runtime_error("Mirror capture exceeded substep cap");
                        continue;
                    }
                    const int control = world.motor.navigation.motion.controls;
                    const double time_s = control * tail::motor_control_s;
                    float observation[navchooser::inputs];
                    navchooser::observe(world, larger_pond, observation, models.distant_feedback);
                    actor.forward(observation, 1);
                    const float* logits = actor.output();
                    require(std::all_of(logits, logits + navchooser::actions, p::finite_number), "Nonfinite chooser logit");
                    const int action = int(std::max_element(logits, logits + navchooser::actions) - logits);
                    float actual_logits[navchooser::actions];
                    for (int i = 0; i < navchooser::actions; ++i) actual_logits[i] = logits[i];
                    float max_logit = *std::max_element(logits, logits + navchooser::actions);
                    double denominator = 0.;
                    float probabilities[navchooser::actions];
                    for (int i = 0; i < navchooser::actions; ++i) denominator += std::exp(double(logits[i] - max_logit));
                    require(std::isfinite(denominator) && denominator > 0., "Invalid softmax normalizer");
                    for (int i = 0; i < navchooser::actions; ++i)
                        probabilities[i] = float(std::exp(double(logits[i] - max_logit)) / denominator);

                    float mirrored_observation[navchooser::inputs];
                    reflect_observation(observation, mirrored_observation);
                    actor.forward(mirrored_observation, 1);
                    const float* transformed = actor.output();
                    float mirror_logits[navchooser::actions], mirror_probabilities[navchooser::actions];
                    for (int i = 0; i < navchooser::actions; ++i) mirror_logits[i] = transformed[i];
                    const int mirror_action = int(std::max_element(mirror_logits, mirror_logits + navchooser::actions) - mirror_logits);
                    const int expected_mirror_action = (action / navchooser::rate_count) * navchooser::rate_count +
                        (navchooser::rate_count - 1 - action % navchooser::rate_count);
                    const float mirror_max = *std::max_element(mirror_logits, mirror_logits + navchooser::actions);
                    double mirror_denominator = 0.;
                    for (int i = 0; i < navchooser::actions; ++i)
                        mirror_denominator += std::exp(double(mirror_logits[i] - mirror_max));
                    for (int i = 0; i < navchooser::actions; ++i)
                        mirror_probabilities[i] = float(std::exp(double(mirror_logits[i] - mirror_max)) / mirror_denominator);

                    bool current_course_valid = false;
                    const V current_course = course(world, current_course_valid);
                    const double interval_s = previous_time >= 0. ? time_s - previous_time : 0.;
                    const bool measured_rate_valid = previous_time >= 0. && previous_course_valid && current_course_valid && interval_s > 0.;
                    const double measured_rate = measured_rate_valid ? signed_degrees(previous_course, current_course) / interval_s : 0.;
                    const float requested_rate = navchooser::action_rate_deg_s(action);
                    constexpr float requested_speeds[3]{.006f,.008f,.012f};
                    const float requested_speed = requested_speeds[action / navchooser::rate_count];
                    const auto sample = fast::feedback_sample(world.motor);
                    const double speed_mm_s = 1000. * p::norm(sample.velocity_m_s);
                    const double clearance_mm = 1000. * tail::submerged_gap_m(larger_pond,
                        world.motor.navigation.motion.body, world.pose);
                    const double depth_error_mm = 1000. * std::abs(world.motor.navigation.motion.request.origin_m.y - world.pose.com_m.y);

                    decisions << case_name << ',' << (mirrored ? 1 : 0) << ',' << paired_id << ',' << control << ',' << time_s << ','
                        << world.pose.com_m.x << ',' << world.pose.com_m.y << ',' << world.pose.com_m.z << ','
                        << (current_course_valid ? current_course.x : 0.) << ',' << (current_course_valid ? current_course.z : 0.) << ','
                        << (current_course_valid ? 1 : 0) << ',' << speed_mm_s << ',' << clearance_mm << ',' << world.pose.tilt_deg << ','
                        << depth_error_mm << ',' << previous_action << ',';
                    if (previous_action >= 0) decisions << navchooser::action_rate_deg_s(previous_action);
                    decisions << ',' << interval_s << ',';
                    if (measured_rate_valid) decisions << measured_rate;
                    decisions << ',' << (measured_rate_valid ? 1 : 0) << ',';
                    if (previous_motor_valid) decisions << previous_motor_means[0];
                    decisions << ',';
                    if (previous_motor_valid) decisions << previous_motor_means[1];
                    decisions << ',';
                    if (previous_motor_valid) decisions << previous_motor_means[2];
                    decisions << ',' << action << ',' << 1000. * requested_speed << ',' << requested_rate << ",0";
                    for (float value : observation) decisions << ',' << value;
                    for (int i = 0; i < navchooser::actions; ++i) decisions << ',' << actual_logits[i];
                    for (float probability : probabilities) decisions << ',' << probability;
                    decisions << ',' << mirror_action << ',' << expected_mirror_action << ','
                        << (mirror_action == expected_mirror_action ? 1 : 0);
                    for (float value : mirror_logits) decisions << ',' << value;
                    for (float value : mirror_probabilities) decisions << ',' << value;
                    decisions << '\n';
                    ++decision_count;

                    previous_action = action;
                    previous_time = time_s;
                    previous_course = current_course;
                    previous_course_valid = current_course_valid;
                    require(navchooser::accept(world, action), "Installed argmax action rejected");
                    double latent_sum[3]{};
                    int latent_samples = 0;
                    while (world.motor.navigation.motion.controls - control < navchooser::decision_controls && !world.fault) {
                        float interval_latent[3]{}; motor_mean(world, models, interval_latent);
                        for (int j = 0; j < 3; ++j) latent_sum[j] += interval_latent[j];
                        ++latent_samples;
                        const auto step = navchooser::advance(world, models.gait.data(), models.packed_motor.data(),
                            larger_pond, 4);
                        attempted += uint64_t(step.attempted_substeps);
                        accepted += uint64_t(step.accepted_substeps);
                        total_attempted += uint64_t(step.attempted_substeps);
                        total_accepted += uint64_t(step.accepted_substeps);
                        if (std::isfinite(world.min_gap_m))
                            minimum_clearance_mm = std::min(minimum_clearance_mm, 1000. * double(world.min_gap_m));
                        const auto actual = fast::feedback_sample(world.motor);
                        if (actual.reliable) { speed_sum += p::norm(actual.velocity_m_s); ++speed_samples; }
                        if (total_attempted > max_substeps) throw std::runtime_error("Mirror capture exceeded substep cap");
                    }
                    previous_motor_valid = latent_samples > 0;
                    if (previous_motor_valid)
                        for (int j = 0; j < 3; ++j) previous_motor_means[j] = latent_sum[j] / latent_samples;
                }
                const double duration_s = accepted / 800.;
                const char* stop = world.fault ? "native_fault" : "horizon";
                episodes << case_name << ',' << mirrored << ',' << paired_id << ',' << start_depth_mm << ','
                    << duration_s << ',' << decision_count << ',' << attempted << ',' << accepted << ','
                    << minimum_clearance_mm << ',' << world.peak_tilt_deg << ',' << 1000. * world.peak_depth_error_m << ','
                    << (speed_samples ? speed_sum * 1000. / speed_samples : 0.) << ',' << world.pose.com_m.x << ','
                    << world.pose.com_m.z << ',' << world.fault << ',' << stop << ',' << initial_mirror_error << ','
                    << initial_mirror_feature << ",0\n";
                if (world.fault && world.fault != navchooser::Clearance && world.fault != navchooser::PoseEnvelope &&
                    world.fault != navchooser::CueUnavailable)
                    throw std::runtime_error("Unexpected native fault during inference capture");
                ++case_number;
            }
    }
    require(case_number == 8, "Missing mirrored fixture episodes");
    std::ofstream manifest(output / "manifest.json");
    manifest.exceptions(std::ios::failbit | std::ios::badbit);
    manifest << "{\"schema\":1,\"mode\":\"installed-chooser-mirrored-inference\",\"chooser_actions\":15,"
        << "\"chooser_inputs\":35,\"policy_selection\":\"argmax\",\"sampling_seed\":null,"
        << "\"depth_mm\":" << depth << ",\"episodes\":" << case_number << ",\"episode_horizon_s\":" << horizon_seconds
        << ",\"max_attempted_substeps\":" << max_substeps << ",\"attempted_substeps\":" << total_attempted
        << ",\"accepted_substeps\":" << total_accepted << ",\"optimizer_updates\":0,\"resets\":0,"
        << "\"wall_s\":" << std::chrono::duration<double>(Clock::now() - begin).count() << "}\n";
    std::cout << "mirror capture episodes=" << case_number << " attempted_substeps=" << total_attempted
        << " optimizer_updates=0\n";
    return 0;
}
} // namespace mirror_capture

#ifndef CUDARL_MIRROR_CAPTURE_NO_MAIN
int main(int argc, char** argv) {
    try {
        if (argc != 8 || std::string(argv[7]) != "--mirror-capture")
            throw std::runtime_error("Expected GAIT MOTOR CHOOSER STARTS OUTPUT MATERIAL --mirror-capture");
        const auto begin = Clock::now();
        Models models;
        models.gait = tail::read_navigation_weights(argv[1], tail::NavigationMode::Gait);
        models.motor = tail::steering::read_model(argv[2]);
        models.config.study = tail::steering::Study::Rate;
        models.config.material = tail::steering::read_material(argv[6]);
        if (models.motor.kind < tail::steering::Kind::ProgramScalar || models.motor.material != models.config.material)
            throw std::runtime_error("Motor/material binding mismatch");
        models.packed_motor = models.motor.weights;
        models.packed_motor.insert(models.packed_motor.end(), models.motor.frozen_skip.begin(), models.motor.frozen_skip.end());
        tail::fast::validate_frozen_gait(models.gait);
        models.policy = cudarl::flexible_tail::rate_chooser::read_weights(argv[3], &models.distant_feedback);
        models.starts = tail::read_navigation_worlds(argv[4]);
        return mirror_capture::run(models, fs::u8path(argv[5]), begin);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 2;
    }
}
#endif



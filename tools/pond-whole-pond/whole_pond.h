#pragma once
// Whole-pond exploration chooser, version 2 (version 1 plus the motor's course
// error as input 47; version-1 models load with a zero column for it).
//
// One chooser selects the existing 15 speed/course-rate requests every 0.8 s
// for the frozen fitted gait and motor 88. Nothing here steers, applies a
// force, moves the body or overrides an action: it defines what the chooser
// senses, how a fresh training start is placed, and the model file format.
//
// Sensing is built from the same local clearance certificate that the guard
// uses (so the inputs stay well defined and in range right where the guard
// acts), the true pond bed under points around the swimmer, visitation
// memory, and the swimmer's own position, course and request.
#ifndef CUDARL_WHOLE_POND
#error "Build whole-pond targets with CUDARL_WHOLE_POND (disables the legacy approach penalty)"
#endif
#if !defined(CUDARL_LOCAL_WET_CLEARANCE) || !defined(CUDARL_LOCAL_CAPSULE_FOOTPRINT) || !defined(CUDARL_CERTIFY_CAPSULE)
#error "Whole-pond targets use the local clearance certificate for the guard and the senses"
#endif
#include "rl/flexible_tail_rate_chooser.h"
#include "core/checkpoint.h"
#include "core/rng.h"
#include "nn/mlp_spec.h"
#include <cmath>
#include <random>

namespace cudarl::flexible_tail::whole_pond {
namespace rc = rate_chooser;
namespace geometry = pond_geometry_v1;

inline constexpr uint32_t magic = 0x444e5057; // "WPND"
#ifdef CUDARL_WHOLE_POND_COMMIT
// Version 3, heading commit: an action picks a new target heading relative to the
// current one (0 keeps it) and a speed. The target then holds until the chooser
// changes it, so a straight leg needs no repeated choice. The request jumps to
// the target; there is no rate limit or smoothing between the chooser and the
// motor, and the body turns only through the motor and the water.
#if defined(CUDARL_WHOLE_POND_STALE) && !defined(CUDARL_WHOLE_POND_COMMIT)
#error "The visit-memory chooser (version 4) builds on the heading-commit chooser"
#endif
#ifdef CUDARL_WHOLE_POND_STALE
// Version 4: version 3 plus a whole-pond memory of when each 5 cm patch was last
// visited, sensed out to 70 cm along the seven bearings, with long-range bed room.
inline constexpr uint32_t version = 4;
#else
inline constexpr uint32_t version = 3;
#endif
inline constexpr int commit_offsets = 7, speeds = 2; // 8 or 12 mm/s (the shared categorical PPO kernels take at most 16 actions)
CUDARL_HD inline float commit_offset_deg(int action) {
    constexpr float offsets[commit_offsets]{-90.f, -45.f, -20.f, 0.f, 20.f, 45.f, 90.f};
    return offsets[action % commit_offsets];
}
#else
inline constexpr uint32_t version = 2;
#endif
inline constexpr int bearings = 7;
inline constexpr int v1_inputs = 11 + bearings + 2 * bearings + 2 * bearings + 1; // 47
inline constexpr int v3_inputs = v1_inputs + 1; // 48
#ifdef CUDARL_WHOLE_POND_STALE
inline constexpr int stale_ranges = 4; // 80, 200, 400, 700 mm
inline constexpr int v4a_inputs = v3_inputs + stale_ranges * bearings + 2 * bearings + 1; // 91 (first version-4 files)
inline constexpr int inputs = v4a_inputs + 1; // 92: plus recent laps around the pond
#else
inline constexpr int inputs = v3_inputs; // 48
#endif
#ifdef CUDARL_WHOLE_POND_COMMIT
inline constexpr int actions = commit_offsets * speeds; // 14
#else
inline constexpr int actions = rc::actions;
#endif
inline constexpr int hidden = 64;
inline constexpr float probe_gap_m = .040f, near_m = .080f, far_m = .200f;
inline constexpr float gap_scale_m = .030f, room_scale_m = .050f;
#ifndef CUDARL_WHOLE_POND_COMMIT
static_assert(actions == 15, "whole-pond v1/v2 use the 15 speed/course-rate requests");
#endif

// Apply one chooser action at a decision boundary.
CUDARL_HD inline bool accept(rc::World& w, int action) {
#ifdef CUDARL_WHOLE_POND_COMMIT
    if (action < 0 || action >= actions) return false;
    // Zero course rate at the chosen speed; then move the held target heading.
    if (!rc::accept(w, (1 + action / commit_offsets) * rc::rate_count + rc::rate_count / 2)) return false;
    const float offset = commit_offset_deg(action);
    if (offset != 0.f) {
        const auto turn = physics::axis_rotation({0.f, 1.f, 0.f}, offset * (pi / 180.f));
        auto& nav = w.motor.navigation;
        for (int leg = 0; leg < nav.leg_count; ++leg) {
            auto h = turn.rotate(nav.legs[leg].heading); h.y = 0.f;
            nav.legs[leg].heading = h / physics::norm(h);
        }
        prepare_navigation(nav);
        ++w.turns;
    }
    return true;
#else
    return rc::accept(w, action);
#endif
}

CUDARL_HD inline float bearing_rad(int i) { return (i - bearings / 2) * (pi / 6.f); } // -90..90 deg

CUDARL_HD inline float clamp1(float v) { return v < -1.f ? -1.f : v > 1.f ? 1.f : v; }

// Vertical room between the body's lowest point and the true bed at a point.
// Dry land or an invalid query reads as no room.
CUDARL_HD inline float bed_room(const geometry::Parameters& pond, float body_bottom_y, physics::V point) {
    const auto q = geometry::sample(pond, point.x, point.z);
    if (!q.valid || q.region == geometry::DryLand) return -1.f;
    return clamp1((body_bottom_y - float(q.height_m)) / room_scale_m);
}

// Room between the translated envelope balls (11 mm head, 12 mm tail
// stations) and the true bed or water surface, sampled under each ball centre.
// A cheap sensory estimate of the certificate, not a proof.
CUDARL_HD inline float envelope_room(const geometry::Parameters& pond, const physics::BodyState& body,
                                     const Snapshot& pose, physics::V shift) {
    float room = 1.f;
    const auto ball = [&](physics::V c, float r) {
        c += shift;
        const auto q = geometry::sample(pond, c.x, c.z);
        const float bed = (!q.valid || q.region == geometry::DryLand) ? 1.f : float(q.height_m);
        room = fminf(room, fminf(c.y - r - bed, -c.y - r));
    };
    ball(body.position * physics::scale, .011f);
    for (const auto& p : pose.spine_m) ball(p, .012f);
    return room;
}

// True when a horizontal heading points toward the nearby bank: its bed
// normal's horizontal part points into the pond, and the heading opposes it.
CUDARL_HD inline bool approaching(const geometry::Parameters& pond, physics::V position, physics::V heading) {
    const auto q = geometry::sample(pond, position.x, position.z);
    if (!q.valid) return true;
    return float(q.normal.x) * heading.x + float(q.normal.z) * heading.z < 0.f;
}

CUDARL_HD inline void observe(const rc::World& w, const geometry::Parameters& pond, float (&out)[inputs]) {
    for (auto& v : out) v = 0.f;
    const auto& nav = w.motor.navigation;
    const auto& body = nav.motion.body;
    const auto sample = fast::feedback_sample(w.motor);
    auto course = sample.reliable ? sample.velocity_m_s : body.orientation.rotate({1, 0, 0});
    course.y = 0;
    const float speed = sample.reliable ? physics::norm(course) : 0.f;
    const float length = physics::norm(course);
    course = length > 1e-6f ? course / length : physics::V{1, 0, 0};
    out[0] = clamp1(float(shoreline_clearance_m(pond, body, w.pose)) / gap_scale_m);
    out[1] = w.pose.com_m.x / float(pond.water_radius_x_m);
    out[2] = w.pose.com_m.z / float(pond.water_radius_z_m);
    out[3] = course.x;
    out[4] = course.z;
    out[5] = fminf(speed / .012f, 2.f);
    out[6] = (w.config.target_speed_m_s - .008f) / .004f;
    out[7] = w.config.desired_course_rate_rad_s / (8.f * pi / 180.f);
    out[8] = clamp1((nav.motion.request.origin_m.y + .076f) / .004f);
    out[9] = physics::clamp(w.stall_s / 2.f, 0.f, 1.f);
    out[10] = body.angle[2] / .2f;
    const float bottom = w.pose.com_m.y - .011f;
    for (int i = 0; i < bearings; ++i) {
        const auto d = physics::axis_rotation({0, 1, 0}, bearing_rad(i)).rotate(course);
        out[11 + i] = clamp1(envelope_room(pond, body, w.pose, d * probe_gap_m) / gap_scale_m);
        out[18 + i] = bed_room(pond, bottom, w.pose.com_m + d * near_m);
        out[25 + i] = bed_room(pond, bottom, w.pose.com_m + d * far_m);
        out[32 + i] = chooser::novelty_at(w, w.pose.com_m + d * near_m, nav.motion.controls);
        out[39 + i] = chooser::novelty_at(w, w.pose.com_m + d * far_m, nav.motion.controls);
    }
    out[46] = chooser::novelty_at(w, w.pose.com_m, nav.motion.controls);
    // The motor tracks a requested course; past ~100 degrees of error it
    // switches gait (a 23 mm/s surge or a weak under-turn). Seeing the error
    // lets the chooser keep requests the motor can follow.
    out[47] = sample.reliable ? yaw_offset_error(sample.velocity_m_s, nav.motion.request.heading) / pi : 0.f;
}

#ifdef CUDARL_WHOLE_POND_STALE
// ---- Whole-pond visit memory ----------------------------------------------------
// The last time (in controls) the swimmer's centre of mass entered each 5 cm patch
// of a grid covering the pond. "Staleness" rises from 0 a minute after a visit to
// 1 after stale_ramp_s; a never-visited patch reads 1. It is memory and sensing
// only: it never moves the body or picks an action.
inline constexpr int stale_nx = 38, stale_nz = 26;
inline constexpr float stale_cell_m = .05f, stale_x0 = -.95f, stale_z0 = -.65f;
inline constexpr float stale_delay_s = 60.f, stale_ramp_s = 900.f;
struct Stale {
    int32_t last[stale_nx * stale_nz];
    int32_t cell;
    float laps_per_hour; // recent net turning of the swim course, in turns per hour (1-minute average)
    float angle; bool angle_valid;
    physics::V previous; bool previous_valid;
    bool inside; float entry; float crossed; // centre crossing: entered the inner half of the pond and left it on the far side; crossed = straightness of that pass (0 if none)
    physics::V entry_point; float inside_path; physics::V last_point;
};
CUDARL_HD inline int stale_index(physics::V p) {
    const int ix = int(floorf((p.x - stale_x0) / stale_cell_m)), iz = int(floorf((p.z - stale_z0) / stale_cell_m));
    return ix < 0 || iz < 0 || ix >= stale_nx || iz >= stale_nz ? -1 : iz * stale_nx + ix;
}
CUDARL_HD inline void stale_reset(Stale& s) {
    for (auto& v : s.last) v = -1;
    s.cell = -1;
    s.laps_per_hour = 0.f; s.angle = 0.f; s.angle_valid = false; s.previous = {}; s.previous_valid = false; s.inside = false; s.entry = 0.f; s.crossed = 0.f; s.entry_point = {}; s.inside_path = 0.f; s.last_point = {};
}
CUDARL_HD inline float stale_value(const Stale& s, int index, int control) {
    if (index < 0) return -1.f;
    if (s.last[index] < 0) return 1.f;
    const float age = (control - s.last[index]) * motor_control_s;
    return physics::clamp((age - stale_delay_s) / stale_ramp_s, 0.f, 1.f);
}
// Once per decision: update the 1-minute average of the course's net turning
// (turns per hour, signed). Circling, whether around the pond or in small local
// loops, keeps it high; straight legs with turns both ways keep it near zero.
// The course comes from the centre-of-mass travel over each decision; heading
// differences telescope, so tail-beat wobble does not accumulate.
inline constexpr float laps_window_s = 60.f; // about the chooser's planning horizon (gamma .994 at 0.8 s is about 2 minutes)
CUDARL_HD inline void laps_update(Stale& s, const geometry::Parameters& pond, physics::V com) {
    (void)pond;
    if (!s.previous_valid) { s.previous = com; s.previous_valid = true; return; }
    const float dx = com.x - s.previous.x, dz = com.z - s.previous.z;
    s.previous = com;
    if (dx * dx + dz * dz < 1e-8f) return; // under 0.1 mm: no course this decision
    const float a = atan2f(dz, dx);
    if (s.angle_valid) {
        float d = a - s.angle;
        d = atan2f(sinf(d), cosf(d));
        const float decision_s = rc::decision_controls * motor_control_s;
        const float rate = d / (2.f * pi) * 3600.f / decision_s;
        const float k = decision_s / laps_window_s;
        s.laps_per_hour += k * (rate - s.laps_per_hour);
    }
    s.angle = a; s.angle_valid = true;
}
// Record the patch under the centre of mass. Returns the staleness of a newly
// entered patch (before marking it), or 0 while still in the same patch.
CUDARL_HD inline float stale_update(Stale& s, const geometry::Parameters& pond, physics::V com, int control) {
    laps_update(s, pond, com);
    {   // centre crossing (the same test as the lap analysis): exits more than 120 degrees around from its entry
        const float x = com.x / float(pond.water_radius_x_m), z = com.z / float(pond.water_radius_z_m);
        const bool in = x * x + z * z < .25f;
        s.crossed = 0.f;
        if (in && !s.inside) { s.entry = atan2f(z, x); s.entry_point = com; s.inside_path = 0.f; }
        else if (s.inside) s.inside_path += sqrtf((com.x - s.last_point.x) * (com.x - s.last_point.x) + (com.z - s.last_point.z) * (com.z - s.last_point.z));
        if (!in && s.inside) {
            float d = atan2f(z, x) - s.entry; d = fabsf(atan2f(sinf(d), cosf(d)));
            if (d > 2.f * pi / 3.f) { // straightness: straight-line distance over path length through the middle
                const float chord = sqrtf((com.x - s.entry_point.x) * (com.x - s.entry_point.x) + (com.z - s.entry_point.z) * (com.z - s.entry_point.z));
                s.crossed = s.inside_path > 1e-4f ? fminf(chord / s.inside_path, 1.f) : 0.f;
            }
        }
        s.inside = in; s.last_point = com;
    }
    const int index = stale_index(com);
    if (index < 0 || index == s.cell) return 0.f;
    const float value = stale_value(s, index, control);
    s.last[index] = control;
    s.cell = index;
    return value;
}
// Staleness at a point; dry land or outside the grid reads -1.
CUDARL_HD inline float stale_at(const Stale& s, const geometry::Parameters& pond, physics::V p, int control) {
    const auto q = geometry::sample(pond, p.x, p.z);
    if (!q.valid || q.region == geometry::DryLand) return -1.f;
    return stale_value(s, stale_index(p), control);
}
// ---- Left-right mirror (version 5) -----------------------------------------------
// A version-5 chooser has no built-in preference for a side: its action
// probabilities are the average of the network on the observation and, with left
// and right swapped, on the mirror-image observation (z -> -z). Then the mirror
// image of any situation gets the mirror image of the same choice, so a habit of
// always turning one way cannot form; turning away from the nearer bank still can.
// The network still makes every choice; nothing is scripted.
inline constexpr uint32_t mirror_version = 5;
// Which input a mirrored input reads, and with what sign.
CUDARL_HD inline int mirror_source(int k, float& sign) {
    sign = 1.f;
    if (k == 2 || k == 4 || k == 7 || k == 10 || k == 47 || k == inputs - 1) { sign = -1.f; return k; }
    const auto fan = [&](int first) { return k >= first && k < first + bearings; };
    for (int first = 11; first <= 39; first += bearings) if (fan(first)) return first + bearings - 1 - (k - first);
    for (int first = v3_inputs; first < v4a_inputs - 1; first += bearings) if (fan(first)) return first + bearings - 1 - (k - first);
    return k;
}
CUDARL_HD inline void mirror_inputs(const float* in, float* out) {
    for (int k = 0; k < inputs; ++k) { float s; const int src = mirror_source(k, s); out[k] = s * in[src]; }
}
// The same speed with the opposite heading offset.
CUDARL_HD inline int mirror_action(int a) { const int o = a % commit_offsets; return a - o + (commit_offsets - 1 - o); }
// Symmetric logits from the network's outputs on an observation (f) and on its mirror (g).
CUDARL_HD inline void symmetric_logits(const float* f, const float* g, float* out) {
    for (int a = 0; a < actions; ++a) out[a] = .5f * (f[a] + g[mirror_action(a)]);
}

CUDARL_HD inline void observe(const rc::World& w, const Stale& s, const geometry::Parameters& pond, float (&out)[inputs]) {
    observe(w, pond, out);
    const auto& nav = w.motor.navigation;
    const auto& body = nav.motion.body;
    const auto sample = fast::feedback_sample(w.motor);
    auto course = sample.reliable ? sample.velocity_m_s : body.orientation.rotate({1, 0, 0});
    course.y = 0;
    const float length = physics::norm(course);
    course = length > 1e-6f ? course / length : physics::V{1, 0, 0};
    constexpr float ranges[stale_ranges]{.080f, .200f, .400f, .700f};
    const int control = nav.motion.controls;
    const float bottom = w.pose.com_m.y - .011f;
    for (int i = 0; i < bearings; ++i) {
        const auto d = physics::axis_rotation({0, 1, 0}, bearing_rad(i)).rotate(course);
        for (int r = 0; r < stale_ranges; ++r)
            out[v3_inputs + r * bearings + i] = stale_at(s, pond, w.pose.com_m + d * ranges[r], control);
        out[v3_inputs + stale_ranges * bearings + i] = bed_room(pond, bottom, w.pose.com_m + d * .400f);
        out[v3_inputs + stale_ranges * bearings + bearings + i] = bed_room(pond, bottom, w.pose.com_m + d * .700f);
    }
    out[v4a_inputs - 1] = stale_value(s, stale_index(w.pose.com_m), control);
    out[inputs - 1] = clamp1(s.laps_per_hour / 20.f);
}
#endif

inline nn::MlpSpec actor_spec() {
    return {{inputs, hidden, hidden, actions}, {nn::Activation::Tanh, nn::Activation::Tanh, nn::Activation::Identity}};
}
inline nn::MlpSpec critic_spec() {
    return {{inputs, hidden, hidden, 1}, {nn::Activation::Tanh, nn::Activation::Tanh, nn::Activation::Identity}};
}

// ---- Training starts -------------------------------------------------------
// Each fresh start picks a depth, an archived swimming phase at that depth, a
// heading and a position. Half the starts are drawn anywhere certified; the
// other half must begin within 30 mm of certified clearance loss, so the
// chooser regularly practises swimming near the bank. This only sets the
// initial condition of a new episode.
struct StartDraw {
    physics::V position{};
    float yaw = 0;
    int depth = 0, phase = 0;
};

CUDARL_HD inline float uniform(uint32_t seed, uint32_t a, uint32_t b) {
    return (rng::hash_u32(seed ^ rng::hash_u32(a * 0x9e3779b9u + b)) >> 8) * (1.f / 16777216.f);
}

// ---- Action sampling (host) ---------------------------------------------------
// The deployed chooser samples its trained policy; the evaluator and the Godot
// bridge share this exact routine (MSVC std::mt19937 + uniform_real_distribution).
template<class Rng>
inline int sample_action(const float* logits, Rng& rng, float temperature = 1.f) {
    int best = 0;
    for (int a = 1; a < actions; ++a) if (logits[a] > logits[best]) best = a;
    double p[actions], total = 0;
    for (int a = 0; a < actions; ++a) total += p[a] = std::exp(double(logits[a] - logits[best]) / temperature);
    double u = std::uniform_real_distribution<double>(0, total)(rng);
    int choice = 0;
    for (; choice + 1 < actions && (u -= p[choice]) > 0; ++choice) {}
    return choice;
}

// ---- Model file ------------------------------------------------------------
inline uint32_t mirror_version_or_throw() {
#ifdef CUDARL_WHOLE_POND_STALE
    return mirror_version;
#else
    throw std::runtime_error("Mirror-symmetric choosers need the visit-memory build");
#endif
}
inline void write_actor(const std::string& path, const std::vector<float>& weights, bool symmetric = false) {
    if (weights.size() != size_t(actor_spec().num_params())) throw std::runtime_error("Whole-pond actor size");
    for (float x : weights) if (!physics::finite_number(x)) throw std::runtime_error("Nonfinite whole-pond actor");
    checkpoint::Writer out;
    out.value(magic); out.value(symmetric ? mirror_version_or_throw() : version); out.value(inputs); out.value(hidden); out.value(actions);
    out.value(rc::decision_controls);
    out.array(weights);
    checkpoint::write_atomic(path, out.data);
}
// A version-1 network (47 inputs) as a version-2 network: the first layer gains
// a zero weight column for the new input, so its outputs are unchanged.
// A network with fewer inputs as one with `inputs`: the first layer gains zero
// weight columns for the new inputs, so its outputs are unchanged.
inline std::vector<float> expand_inputs(const std::vector<float>& old, int old_inputs, int outputs) {
    const nn::MlpSpec before{{old_inputs, hidden, hidden, outputs}, {nn::Activation::Tanh, nn::Activation::Tanh, nn::Activation::Identity}};
    if (old.size() != size_t(before.num_params())) throw std::runtime_error("Whole-pond network size");
    std::vector<float> out;
    out.reserve(old.size() + size_t(hidden) * (inputs - old_inputs));
    for (int o = 0; o < hidden; ++o) {
        out.insert(out.end(), old.begin() + o * old_inputs, old.begin() + (o + 1) * old_inputs);
        out.insert(out.end(), size_t(inputs - old_inputs), 0.f);
    }
    out.insert(out.end(), old.begin() + hidden * old_inputs, old.end());
    return out;
}
inline std::vector<float> expand_v1(const std::vector<float>& old, int outputs) { return expand_inputs(old, v1_inputs, outputs); }
inline std::vector<float> read_actor(const std::string& path, bool* symmetric = nullptr) {
    if (symmetric) *symmetric = false;
    auto bytes = checkpoint::read(path); checkpoint::Reader in{bytes};
    if (in.value<uint32_t>() != magic) throw std::runtime_error("Not a whole-pond actor");
    const auto file_version = in.value<uint32_t>();
#ifdef CUDARL_WHOLE_POND_STALE
    // A version-3 (heading-commit) actor loads with zero columns for the memory senses.
    if (file_version != 3 && file_version != 4 && file_version != mirror_version) throw std::runtime_error("Not a heading-commit (version 3, 4 or 5) whole-pond actor");
    // A version-5 actor is only ever run with its mirror average.
    if (file_version == mirror_version && !symmetric) throw std::runtime_error("This chooser is mirror-symmetric (version 5); this program does not run it that way");
    if (symmetric) *symmetric = file_version == mirror_version;
    const int file_inputs = in.value<int>();
    if (file_version == mirror_version && file_inputs != inputs) throw std::runtime_error("Version-5 actor input count");
    if ((file_version == 3) != (file_inputs == v3_inputs) || (file_inputs != v3_inputs && file_inputs != v4a_inputs && file_inputs != inputs) || in.value<int>() != hidden || in.value<int>() != actions || in.value<int>() != rc::decision_controls)
        throw std::runtime_error("Whole-pond actor schema mismatch");
    const nn::MlpSpec file_spec{{file_inputs, hidden, hidden, actions}, {nn::Activation::Tanh, nn::Activation::Tanh, nn::Activation::Identity}};
    std::vector<float> weights = expand_inputs(in.array<float>(file_spec.num_params()), file_inputs, actions);
#else
#ifdef CUDARL_WHOLE_POND_COMMIT
    if (file_version != version) throw std::runtime_error("Not a heading-commit (version 3) whole-pond actor");
#endif
    const int file_inputs = file_version == 1 ? v1_inputs : inputs;
    if ((file_version != 1 && file_version != version) || in.value<int>() != file_inputs ||
        in.value<int>() != hidden || in.value<int>() != actions || in.value<int>() != rc::decision_controls)
        throw std::runtime_error("Whole-pond actor schema mismatch");
    std::vector<float> weights;
    if (file_version == 1) weights = expand_v1(in.array<float>((v1_inputs + 1) * hidden + (hidden + 1) * hidden + (hidden + 1) * actions), actions);
    else weights = in.array<float>(actor_spec().num_params());
#endif
    in.finish();
    if (weights.size() != size_t(actor_spec().num_params())) throw std::runtime_error("Whole-pond actor size");
    for (float x : weights) if (!physics::finite_number(x)) throw std::runtime_error("Nonfinite whole-pond actor");
    return weights;
}

#if defined(CUDARL_WHOLE_POND_COMMIT) && !defined(CUDARL_WHOLE_POND_STALE)
// A fresh heading-commit actor that keeps a trained version-2 chooser's sensing
// layers (its sense of banks and open water) and starts its output layer at zero:
// every action is equally likely until training shapes it.
inline std::vector<float> commit_from_v2(const std::vector<float>& v2) {
    const nn::MlpSpec before{{inputs, hidden, hidden, rc::actions}, {nn::Activation::Tanh, nn::Activation::Tanh, nn::Activation::Identity}};
    if (v2.size() != size_t(before.num_params())) throw std::runtime_error("Whole-pond v2 actor size");
    std::vector<float> out(size_t(actor_spec().num_params()), 0.f);
    std::copy(v2.begin(), v2.begin() + before.weight_offset(2), out.begin());
    return out;
}
#endif

} // namespace cudarl::flexible_tail::whole_pond

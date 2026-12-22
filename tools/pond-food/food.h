#pragma once
// Food pellets for the whole-pond chooser (pond life, demo 1).
//
// The creature gets senses for nearby pellets and a hunger drive. Nothing here
// steers, applies a force or moves the body: pellets are points the chooser
// can sense, and a pellet is eaten when the head passes within eat_radius_m of
// it. The chooser still makes every choice through the frozen motor.
//
// The food chooser is the installed mirror-symmetric (version 5) visit-memory
// chooser, unchanged, plus a small food circuit (see Model below) that starts
// with no effect. What it learns live is the link between the new senses and
// the hunger reward.
#include "../pond-whole-pond/whole_pond.h"
#include <cstring>

namespace cudarl::flexible_tail::food {
namespace wp = whole_pond;
namespace geometry = pond_geometry_v1;

inline constexpr uint32_t magic = 0x444e5046; // "FPND"
inline constexpr int max_pellets = 8;       // pellets in one pond at a time
inline constexpr int sensed = 2;            // the nearest two are sensed
inline constexpr int per_pellet = 6;        // present, cos, sin, distance, depth, smell
inline constexpr int food_inputs = sensed * per_pellet + 1; // + hunger
inline constexpr int inputs = wp::inputs + food_inputs;
inline constexpr int actions = wp::actions;
inline constexpr int hidden = wp::hidden; // swimming chooser and critic
inline constexpr float eat_radius_m = .015f;   // head-ball centre to pellet centre (11 mm head + 2 mm pellet + 2 mm mouth reach)
inline constexpr float pellet_radius_m = .002f; // drawn at this size in Godot
inline constexpr float sense_range_m = .300f;  // distance input saturates here
inline constexpr float smell_length_m = .150f; // smell = exp(-distance / smell_length)
inline constexpr float depth_scale_m = .020f;
// The creature holds one depth, so a pellet far above or below it is out of reach for
// now. Senses rank pellets by reach distance: the straight-line distance plus a
// penalty for each metre of depth gap beyond eating reach. Smell follows the same
// distance, so out-of-reach food smells faint even when it is close overhead.
inline constexpr float depth_penalty = 4.f;
CUDARL_HD inline float reach_distance(physics::V d) {
    const float gap = fmaxf(fabsf(d.y) - eat_radius_m, 0.f);
    return physics::norm(d) + depth_penalty * gap;
}
// Hunger: energy runs down while it lives and a pellet restores some of it.
inline constexpr float energy_drain_per_s = 1.f / 300.f;
inline constexpr float pellet_energy = .3f;

// A dropped pellet sinks from just under the surface to its resting depth
// (rest_y) and stays there until eaten.
inline constexpr float sink_speed_m_s = .0025f;  // 2.5 mm/s
inline constexpr float surface_y_m = -.004f;     // a dropped pellet starts just under the surface
inline constexpr float shallowest_rest_m = -.015f;
inline constexpr float rest_above_bed_m = .006f; // a pellet that reaches the bed rests on it

struct Pellet { physics::V p; int id; float rest_y; };
struct Pellets {
    Pellet items[max_pellets];
    int count = 0;
    float energy = .6f;
};

CUDARL_HD inline void sink(Pellets& f, float dt_s) {
    for (int i = 0; i < f.count; ++i) f.items[i].p.y = fmaxf(f.items[i].rest_y, f.items[i].p.y - sink_speed_m_s * dt_s);
}

CUDARL_HD inline float smell_at(float distance_m) { return expf(-distance_m / smell_length_m); }

CUDARL_HD inline physics::V head_m(const rate_chooser::World& w) {
    return w.motor.navigation.motion.body.position * physics::scale;
}

// Food senses, written to out[0 .. food_inputs). The bearing is relative to the
// heading the chooser has asked the motor to hold (its own intention), because
// the chooser's actions turn that heading: a pellet straight along it needs no
// further turn, even while the body is still swinging round to it.
CUDARL_HD inline void observe_food(const rate_chooser::World& w, const Pellets& f, float* out) {
    for (int k = 0; k < food_inputs; ++k) out[k] = 0.f;
    const auto& body = w.motor.navigation.motion.body;
    auto course = w.motor.navigation.motion.request.heading;
    course.y = 0;
    float length = physics::norm(course);
    if (!(length > 1e-6f)) { course = body.orientation.rotate({1, 0, 0}); course.y = 0; length = physics::norm(course); }
    course = length > 1e-6f ? course / length : physics::V{1, 0, 0};
    const physics::V left{course.z, 0.f, -course.x}; // +90 degrees about +y (the same sense as bearing_rad > 0)
    const auto head = head_m(w);
    int order[max_pellets]; float dist[max_pellets];
    for (int i = 0; i < f.count; ++i) { order[i] = i; dist[i] = reach_distance(f.items[i].p - head); }
    for (int i = 1; i < f.count; ++i) // insertion sort, nearest (in reach distance) first
        for (int j = i; j > 0 && dist[order[j]] < dist[order[j - 1]]; --j) { const int t = order[j]; order[j] = order[j - 1]; order[j - 1] = t; }
    for (int s = 0; s < sensed && s < f.count; ++s) {
        const auto& p = f.items[order[s]].p;
        auto d = p - head; const float vertical = d.y; d.y = 0.f;
        const float flat = physics::norm(d);
        float* o = out + s * per_pellet;
        o[0] = 1.f;
        o[1] = flat > 1e-5f ? physics::dot(d, course) / flat : 1.f;
        o[2] = flat > 1e-5f ? physics::dot(d, left) / flat : 0.f;
        o[3] = fminf(physics::norm(p - head) / sense_range_m, 1.f);
        o[4] = wp::clamp1(vertical / depth_scale_m);
        o[5] = smell_at(dist[order[s]]);
    }
    out[sensed * per_pellet] = 1.f - physics::clamp(f.energy, 0.f, 1.f); // hunger
}

// Which input a mirrored input reads, and with what sign (z -> -z swaps left and right).
CUDARL_HD inline int mirror_source(int k, float& sign) {
    if (k < wp::inputs) return wp::mirror_source(k, sign);
    sign = 1.f;
    const int j = k - wp::inputs;
    if (j < sensed * per_pellet && j % per_pellet == 2) sign = -1.f;
    return k;
}
CUDARL_HD inline void mirror_inputs(const float* in, float* out) {
    for (int k = 0; k < inputs; ++k) { float s; const int src = mirror_source(k, s); out[k] = s * in[src]; }
}

// Distance from point p to the segment a-b.
CUDARL_HD inline float segment_distance(physics::V a, physics::V b, physics::V p) {
    const auto ab = b - a;
    const float len2 = physics::dot(ab, ab);
    float t = len2 > 0.f ? physics::dot(p - a, ab) / len2 : 0.f;
    t = physics::clamp(t, 0.f, 1.f);
    return physics::norm(a + ab * t - p);
}

// Eat every pellet the head passed within eat_radius_m of, moving from head
// position a to b. Returns the energy gained; eaten ids go to eaten[] if given.
CUDARL_HD inline float eat(Pellets& f, physics::V a, physics::V b, int* eaten = nullptr, int* eaten_count = nullptr) {
    float gained = 0.f;
    for (int i = 0; i < f.count;) {
        if (segment_distance(a, b, f.items[i].p) < eat_radius_m) {
            const float before = f.energy;
            f.energy = fminf(1.f, f.energy + pellet_energy);
            gained += f.energy - before;
            if (eaten && eaten_count) eaten[(*eaten_count)++] = f.items[i].id;
            f.items[i] = f.items[--f.count];
        } else ++i;
    }
    return gained;
}

// Pellets are dropped only on open water: at (x, z) and all round it out to
// 10 cm the bed lies at least 12 mm below the shallowest resting depth, so
// chasing one never leads the creature right up to the bank.
CUDARL_HD inline bool pellet_place_ok(const geometry::Parameters& pond, float x, float z) {
    const auto bed_ok = [&](float px, float pz) {
        const auto q = geometry::sample(pond, px, pz);
        return q.valid && q.region != geometry::DryLand && float(q.height_m) < shallowest_rest_m - .012f;
    };
    if (!bed_ok(x, z)) return false;
    for (float r : {.04f, .07f, .10f})
        for (int i = 0; i < 12; ++i) {
            const float a = i * (pi / 6.f);
            if (!bed_ok(x + r * cosf(a), z + r * sinf(a))) return false;
        }
    return true;
}

// Resting depth for a pellet at (x, z), u in [0, 1): anywhere from just under the
// surface down to the bed.
CUDARL_HD inline float rest_depth(const geometry::Parameters& pond, float x, float z, float u) {
    const auto q = geometry::sample(pond, x, z);
    const float deepest = float(q.height_m) + rest_above_bed_m;
    return deepest >= shallowest_rest_m ? shallowest_rest_m : shallowest_rest_m + u * (deepest - shallowest_rest_m);
}

// ---- Model -------------------------------------------------------------------
// The food chooser is the installed swimming chooser, left untouched, plus a
// small food circuit whose logits are added to it. The circuit sees the food
// senses, the hunger level and the swimming chooser's bank senses (clearance,
// the near-bank room fan and the water depth 80, 200 and 400 mm out along seven
// bearings), so it can learn to keep away from the bank. It starts with a zero
// output layer, so on day one it changes nothing. Live learning trains only
// the circuit, so the swimming brain cannot be overwritten.
inline constexpr uint32_t version = 4; // 4: senses rank and smell pellets by reach distance
// food, clearance, course error, near-bank room fan, depth 80/200/400 mm out
inline constexpr int module_inputs = food_inputs + 2 + 4 * wp::bearings;
inline constexpr int bed400_input = wp::v3_inputs + wp::stale_ranges * wp::bearings; // whole-pond bed room 400 mm out
inline constexpr int module_hidden = 32;
// The circuit's logits are multiplied by this before being added, so its few
// weights can outvote the swimming chooser's strong habit of holding a heading.
inline constexpr float module_gain = 4.f;
inline nn::MlpSpec module_spec() {
    return {{module_inputs, module_hidden, actions}, {nn::Activation::Tanh, nn::Activation::Identity}};
}
// The circuit's inputs from a full observation (whole-pond inputs then food inputs).
CUDARL_HD inline void module_input(const float* full, float* out) {
    for (int k = 0; k < food_inputs; ++k) out[k] = full[wp::inputs + k];
    out[food_inputs] = full[0];
    out[food_inputs + 1] = full[47];
    for (int i = 0; i < 3 * wp::bearings; ++i) out[food_inputs + 2 + i] = full[11 + i]; // room fan, depth 80 and 200 mm out
    for (int i = 0; i < wp::bearings; ++i) out[food_inputs + 2 + 3 * wp::bearings + i] = full[bed400_input + i];
}
// Fresh circuit: random hidden layer, zero output layer (no effect yet).
inline std::vector<float> fresh_module(uint32_t seed) {
    auto spec = module_spec();
    auto p = nn::init_params(spec, seed);
    for (int i = spec.weight_offset(1); i < spec.num_params(); ++i) p[i] = 0.f;
    return p;
}
// Critic: the swimming critic with zero columns for the food inputs (trained in full).
inline nn::MlpSpec critic_spec() {
    return {{inputs, hidden, hidden, 1}, {nn::Activation::Tanh, nn::Activation::Tanh, nn::Activation::Identity}};
}
// A network with `from` inputs as one with `inputs`: zero weight columns for
// the new inputs, so every output is unchanged.
inline std::vector<float> expand(const std::vector<float>& old, int from, int outputs) {
    const nn::MlpSpec before{{from, hidden, hidden, outputs}, {nn::Activation::Tanh, nn::Activation::Tanh, nn::Activation::Identity}};
    if (old.size() != size_t(before.num_params())) throw std::runtime_error("Food network size");
    std::vector<float> out;
    out.reserve(old.size() + size_t(hidden) * (inputs - from));
    for (int o = 0; o < hidden; ++o) {
        out.insert(out.end(), old.begin() + size_t(o) * from, old.begin() + size_t(o + 1) * from);
        out.insert(out.end(), size_t(inputs - from), 0.f);
    }
    out.insert(out.end(), old.begin() + size_t(hidden) * from, old.end());
    return out;
}

struct Actor { std::vector<float> base, module; uint32_t policy_version = 0; };

inline void write_actor(const std::string& path, const Actor& a) {
    if (a.base.size() != size_t(wp::actor_spec().num_params()) || a.module.size() != size_t(module_spec().num_params()))
        throw std::runtime_error("Food actor size");
    for (float x : a.base) if (!physics::finite_number(x)) throw std::runtime_error("Nonfinite food actor");
    for (float x : a.module) if (!physics::finite_number(x)) throw std::runtime_error("Nonfinite food actor");
    checkpoint::Writer out;
    out.value(magic); out.value(version); out.value(wp::inputs); out.value(module_inputs); out.value(module_hidden);
    out.value(actions); out.value(rate_chooser::decision_controls); out.value(a.policy_version);
    out.array(a.base); out.array(a.module);
    checkpoint::write_atomic(path, out.data);
}
// Reads a food actor, or a mirror-symmetric (version 5) whole-pond actor with
// a circuit that has no effect (policy version 0).
inline Actor read_actor(const std::string& path) {
    auto bytes = checkpoint::read(path);
    uint32_t file_magic = 0;
    if (bytes.size() >= 4) std::memcpy(&file_magic, bytes.data(), 4);
    Actor a;
    if (file_magic == wp::magic) {
        bool symmetric = false;
        a.base = wp::read_actor(path, &symmetric);
        if (!symmetric) throw std::runtime_error("The food chooser starts from a mirror-symmetric (version 5) chooser");
        a.module.assign(size_t(module_spec().num_params()), 0.f);
        return a;
    }
    checkpoint::Reader in{bytes};
    if (in.value<uint32_t>() != magic || in.value<uint32_t>() != version) throw std::runtime_error("Not a food chooser (version 4)");
    if (in.value<int>() != wp::inputs || in.value<int>() != module_inputs || in.value<int>() != module_hidden ||
        in.value<int>() != actions || in.value<int>() != rate_chooser::decision_controls)
        throw std::runtime_error("Food chooser schema mismatch");
    a.policy_version = in.value<uint32_t>();
    a.base = in.array<float>(wp::actor_spec().num_params());
    a.module = in.array<float>(module_spec().num_params());
    in.finish();
    for (float x : a.base) if (!physics::finite_number(x)) throw std::runtime_error("Nonfinite food actor");
    for (float x : a.module) if (!physics::finite_number(x)) throw std::runtime_error("Nonfinite food actor");
    return a;
}

} // namespace cudarl::flexible_tail::food

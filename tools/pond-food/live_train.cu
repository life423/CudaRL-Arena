// Live food learner: native CUDA PPO in practice copies of the pond.
//
// The person drops pellets in Godot. This program runs beside Godot, reads the
// live situation (pellet positions, where the creature is) from a small text
// file, and practises in `worlds` copies of the pond with pellets like those.
// After each short PPO round it publishes the new chooser weights, which the
// Godot bridge swaps into the visible creature.
//
// Frozen: fitted gait, motor, physics, the substep clearance guard and the
// installed mirror-symmetric swimming chooser. Trained: a small food circuit
// whose logits add to the chooser's (zero output layer at first) and the critic.
// Rewards: energy gained by eating (more when hungry), shaping for turning to
// face the nearest pellet, and costs for coming close to or stopping at the
// bank. Safety is learned with constrained PPO: a danger critic (bank stops and close
// calls about 40 s ahead, starting from the swimming chooser's own) and a weight that
// tunes itself to keep danger near a target. No steering, forces or teleports: pellets are sensed points that sink to
// a resting depth, eaten when the head passes within 15 mm of one.
#include "food.h"
#include "habitat_config.h"
#include "nn/adam.h"
#include "nn/mlp_gpu.h"
#include "rl/ppo_kernels.h"
#include <array>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace {
namespace tail = cudarl::flexible_tail;
namespace food = tail::food;
namespace wp = tail::whole_pond;
namespace rc = tail::rate_chooser;
namespace physics = cudarl::physics;
namespace nn = cudarl::nn;
namespace rl = cudarl::rl;
namespace fs = std::filesystem;

constexpr int worlds = 256, decisions = 16, rows = worlds * decisions;
constexpr int batch_size = 1024, epochs = 4, depths = 3, phases = 12;
constexpr int lane_threads = 8;
constexpr float lambda = .95f;
constexpr int max_start_attempts = 64;
constexpr float decision_s = rc::decision_controls * tail::motor_control_s;
static_assert(rows % batch_size == 0);

// What the person's pond looks like right now (from Godot).
struct Live {
    int pellets = 0;
    physics::V pellet[food::max_pellets]{};
    float rest_y[food::max_pellets]{};
    int creature = 0; // 1 when the creature's position below is valid
    physics::V com{};
    float heading_rad = 0;
};

struct Lane {
    rc::World w;
    wp::Stale stale;
    food::Pellets food;
    uint32_t episode = 0;
    int decisions = 0;
    bool needs_start = true, warming = false, has_food = false;
    int attempt = 0;
    int spawned = 0;          // pellets placed this episode (for ids and the RNG stream)
    int last_eat = -100;      // decision of the last bite (stop diagnostics)
    bool close = false;       // ended the last decision within close_m of the bank
    float since_spawn_s[food::max_pellets]{}; // practice seconds each current pellet has waited
};

struct Stats {
    unsigned long long substeps = 0;
    unsigned int starts = 0, failed_starts = 0, clearance = 0, other_faults = 0, time_limits = 0;
    unsigned int eaten = 0, food_decisions = 0;
    unsigned int stop_food = 0, stop_after_bite = 0, stop_fast = 0; // bank stops: in a food swim / within 8 s of a bite / last choice fast
    float stop_near_mm = 0, stop_dy_mm = 0; // bank stops with a pellet: nearest pellet's flat distance and depth gap
    float reach_s = 0; // practice seconds from a pellet appearing to it being eaten, summed
    float reward = 0, food_reward = 0, cost = 0; // cost: danger (bank stops count 1, close calls close_cost)
    unsigned int close_calls = 0;
    unsigned int hover = 0; // food decisions spent within 10 cm (flat) of a pellet it cannot reach at its depth, with none it can
    float pellets_sum = 0, nearest_flat_sum = 0, nearest_dy_sum = 0; // per food decision (diagnostics)
};

struct Settings {
    int episode_decisions = 225; // 3 minutes
    float near_fraction = .3f, deep_fraction = .35f;
    float margin_cost = .3f, margin_m = .050f, fault_cost = 400.f;
    float cost_target_per_h = 1.5f; // constrained PPO (danger critic, self-tuning weight) toward this danger per practice hour, as the swimmer was trained; 0 = off
    float close_cost = 1.f, close_m = .020f; // danger cost of coming within close_m of the bank (once per approach), as in the swimming chooser's training
    float gamma = .95f; // about 16 s: a bank stop counts against the fast chase that led to it (.9 left 3x more stops)
    float entropy = .01f, actor_lr = 3e-3f; // actor_lr: the food circuit
    float start_box = .8f;
    float food_fraction = .9f;       // share of practice swims that have pellets
    float live_start_fraction = .5f; // share of starts placed where the creature is now
    float live_pellet_fraction = .5f;// share of pellets placed where the person's pellets are
    float eat_reward = 2.f;          // per full pellet of energy gained
    float align = 4.f;               // shaping weight on facing the nearest pellet (held heading cosine x smell)
    float reachable_fraction = .7f; // practice pellets resting within 10 mm of the creature's depth
    float pellet_life_s = 180.f;     // a practice pellet not reached in this long is replaced (live pellets wait indefinitely, so practice ones wait long too)
    float near_min_m = .12f, near_max_m = .40f; // practice pellets this far from the head
    int min_pellets = 2, max_pellets_practice = 5;
    int deep_count = 0, deep_rows[depths * phases]{};
    uint32_t seed = 20261220;
};

__device__ float urand(uint32_t seed, uint32_t stream, uint32_t k) { return cudarl::rng::uniform(seed, stream, k); }

__device__ bool candidate(int index, uint32_t episode, int attempt, const tail::NavigationWorld* starts,
                          tail::steering::Kind kind, tail::steering::Config config,
                          const cudarl::pond_geometry_v1::Parameters pond, Settings s, Live live, rc::World& w) {
    const uint32_t stream = uint32_t(index) * 65537u + episode * 7919u;
    const bool near_start = urand(s.seed, stream, 0) < s.near_fraction;
    const bool from_live = live.creature && urand(s.seed, stream, 3) < s.live_start_fraction;
    const int depth = int(urand(s.seed, stream, 1) * depths) % depths;
    const uint32_t k = 8 + attempt * 8;
    const int phase = int(urand(s.seed, stream, k) * phases) % phases;
    const bool deep = s.deep_count > 0 && urand(s.seed, stream, 2) < s.deep_fraction;
    const auto& source = deep ? starts[s.deep_rows[int(urand(s.seed, stream, k) * s.deep_count) % s.deep_count]]
                              : starts[depth * phases + phase];
    physics::V position{(2.f * urand(s.seed, stream, k + 1) - 1.f) * s.start_box * float(pond.water_radius_x_m), 0.f,
                        (2.f * urand(s.seed, stream, k + 2) - 1.f) * s.start_box * float(pond.water_radius_z_m)};
    float aim = 2.f * tail::pi * urand(s.seed, stream, k + 3);
    if (from_live) {
        // Practise from about where the creature is now, heading about its way.
        position = {live.com.x + (urand(s.seed, stream, k + 1) - .5f) * .03f, 0.f, live.com.z + (urand(s.seed, stream, k + 2) - .5f) * .03f};
        aim = live.heading_rad + (urand(s.seed, stream, k + 3) - .5f) * (40.f * tail::pi / 180.f);
    } else if (near_start) {
        const auto q = cudarl::pond_geometry_v1::sample(pond, position.x, position.z);
        if (!q.valid) return false;
        const float inward = atan2f(float(q.normal.z), float(q.normal.x));
        const float side = urand(s.seed, stream, k + 4) < .5f ? -1.f : 1.f;
        aim = inward + side * (tail::pi * .5f - (urand(s.seed, stream, k + 5) * 60.f - 15.f) * (tail::pi / 180.f));
    }
    const auto incoming = source.legs[source.active_leg].heading;
    const auto target = physics::axis_rotation({0, 1, 0}, aim).rotate({1, 0, 0});
    const float yaw = atan2f(physics::cross(incoming, target).y, physics::dot(incoming, target));
    rc::initialize(w, source, position, yaw, kind, config);
    if (w.fault) return false;
    const double gap = tail::shoreline_clearance_m(pond, w.motor.navigation.motion.body, w.pose);
    if (!(gap >= .004) || (near_start && !from_live && gap > .030)) return false;
    return !(gap < .100 && wp::approaching(pond, position, target));
}

__global__ void place_lanes(Lane* lanes, const tail::NavigationWorld* starts, tail::steering::Kind kind,
                            tail::steering::Config config, cudarl::pond_geometry_v1::Parameters pond, Settings s,
                            Live live, Stats* stats) {
    const int i = blockIdx.x, j = threadIdx.x;
    auto& lane = lanes[i];
    if (!lane.needs_start || lane.warming) return;
    rc::World w;
    for (;;) {
        const int attempt = lane.attempt + j;
        const bool ok = attempt < max_start_attempts && candidate(i, lane.episode, attempt, starts, kind, config, pond, s, live, w);
        const unsigned found = __ballot_sync(0xffffffffu, ok);
        if (found) {
            const int first = __ffs(found) - 1;
            __syncwarp();
            if (j == first) { lane.w = w; lane.attempt += first + 1; lane.warming = true; }
            return;
        }
        __syncwarp();
        if (j == 0) {
            if (lane.attempt + 32 >= max_start_attempts) { ++stats[i].failed_starts; ++lane.episode; lane.attempt = 0; }
            else lane.attempt += 32;
        }
        __syncwarp();
    }
}

// Place one new pellet in a food lane: at one of the person's pellets (jittered)
// or 6-35 cm from the head at a random bearing; always at the creature's depth.
__device__ void spawn_pellet(Lane& lane, int lane_index, const cudarl::pond_geometry_v1::Parameters& pond, const Settings& s, const Live& live) {
    if (lane.food.count >= food::max_pellets) return;
    const auto head = food::head_m(lane.w);
    for (int attempt = 0; attempt < 12; ++attempt) {
        const uint32_t stream = uint32_t(lane_index) * 104729u + lane.episode * 7919u + uint32_t(lane.spawned) * 131u + uint32_t(attempt);
        physics::V p; float rest;
        if (live.pellets > 0 && urand(s.seed, stream, 20) < s.live_pellet_fraction) {
            // Near one of the person's pellets, at its depth now and resting depth.
            const int k = min(live.pellets - 1, int(urand(s.seed, stream, 21) * live.pellets));
            p = {live.pellet[k].x + (urand(s.seed, stream, 22) - .5f) * .04f, live.pellet[k].y, live.pellet[k].z + (urand(s.seed, stream, 23) - .5f) * .04f};
            rest = live.rest_y[k];
        } else {
            // A pellet dropped some time ago, part way down to its resting depth.
            // Most practice pellets come to rest within reach of the creature's own
            // depth (it holds one depth), the rest anywhere from surface to bed.
            const float r = s.near_min_m + (s.near_max_m - s.near_min_m) * urand(s.seed, stream, 22), a = 2.f * tail::pi * urand(s.seed, stream, 23);
            p = {head.x + r * cosf(a), 0.f, head.z + r * sinf(a)};
            rest = urand(s.seed, stream, 26) < s.reachable_fraction
                ? fminf(food::shallowest_rest_m, head.y + (2.f * urand(s.seed, stream, 24) - 1.f) * .010f)
                : food::rest_depth(pond, p.x, p.z, urand(s.seed, stream, 24));
            p.y = food::surface_y_m + urand(s.seed, stream, 25) * (rest - food::surface_y_m);
        }
        const float dx = p.x - head.x, dz = p.z - head.z;
        if (dx * dx + dz * dz < .04f * .04f || !food::pellet_place_ok(pond, p.x, p.z)) continue;
        rest = fmaxf(rest, food::rest_depth(pond, p.x, p.z, 1.f)); // never below the bed here
        p.y = fmaxf(p.y, rest);
        lane.food.items[lane.food.count] = {p, lane.spawned, rest};
        lane.since_spawn_s[lane.food.count] = 0.f;
        ++lane.food.count;
        ++lane.spawned;
        return;
    }
    ++lane.spawned;
}

__global__ void observe_lanes(Lane* lanes, cudarl::pond_geometry_v1::Parameters pond, float* obs) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= worlds) return;
    float out[wp::inputs];
    wp::observe(lanes[i].w, lanes[i].stale, pond, out);
    float* o = obs + size_t(i) * food::inputs;
    for (int k = 0; k < wp::inputs; ++k) o[k] = out[k];
    food::observe_food(lanes[i].w, lanes[i].food, o + wp::inputs);
}

// ---- Batched clearance proofs (identical to the whole-pond trainer) ----------
namespace prefetch {
constexpr int capacity = rc::decision_controls * tail::turn_substeps_per_control;
static_assert(capacity % 32 == 0);
struct Query { physics::V head, spine[tail::stations + 1]; double gap; };
struct Record {
    Query* queries; int* count;
    __device__ double operator()(const cudarl::pond_geometry_v1::Parameters& p, const physics::BodyState& b,
                                 const tail::Snapshot& s) const {
        const double broad = tail::submerged_gap_m(p, b, s);
        if (broad > 0 || *count >= capacity) return broad > 0 ? broad : 1.;
        Query& q = queries[(*count)++];
        q.head = b.position;
        for (int i = 0; i <= tail::stations; ++i) q.spine[i] = s.spine_m[i];
        return 1.;
    }
};
struct Certified {
    const Query* queries; int count; int* next;
    __device__ static bool same(physics::V a, physics::V b) {
        return __float_as_uint(a.x) == __float_as_uint(b.x) && __float_as_uint(a.y) == __float_as_uint(b.y) &&
               __float_as_uint(a.z) == __float_as_uint(b.z);
    }
    __device__ double operator()(const cudarl::pond_geometry_v1::Parameters& p, const physics::BodyState& b,
                                 const tail::Snapshot& s) const {
        if (*next < count) {
            const Query& q = queries[*next];
            bool match = same(b.position, q.head);
            for (int i = 0; match && i <= tail::stations; ++i) match = same(s.spine_m[i], q.spine[i]);
            if (match) { ++*next; return q.gap; }
        }
        return tail::motion_wet_gap_m(p, b, s);
    }
};
} // namespace prefetch

__global__ void draft_lanes(const Lane* lanes, const int* action, const float* gait, const float* motor,
                            cudarl::pond_geometry_v1::Parameters pond, prefetch::Query* queries, int* counts) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= worlds) return;
    counts[i] = 0;
    const auto& source = lanes[i].w;
    const bool warm = lanes[i].warming;
    if (tail::submerged_gap_m(pond, source.motor.navigation.motion.body, source.pose) > .02) return;
    auto copy = source;
    if (!warm && !wp::accept(copy, action[i])) return;
    int n = 0;
    rc::advance(copy, gait, motor, pond, rc::decision_controls, false, prefetch::Record{queries + i * prefetch::capacity, &n});
    counts[i] = n;
}

__global__ void certify_queries(prefetch::Query* queries, const int* counts, cudarl::pond_geometry_v1::Parameters pond) {
    const int world = blockIdx.y, j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= counts[world]) return;
    auto& q = queries[world * prefetch::capacity + j];
    physics::BodyState body{}; tail::Snapshot pose{};
    body.position = q.head;
    for (int i = 0; i <= tail::stations; ++i) pose.spine_m[i] = q.spine[i];
    q.gap = tail::motion_wet_gap_m(pond, body, pose);
}

__global__ void step_lanes(Lane* lanes, const int* action, const float* gait, const float* motor,
                           cudarl::pond_geometry_v1::Parameters pond, Settings s, Live live, float* reward, float* done,
                           float* truncated, float* cost, float* final_obs, Stats* stats,
                           const prefetch::Query* queries, const int* counts, float* warmup_row) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= worlds) return;
    auto& lane = lanes[i];
    auto& st = stats[i];
    reward[i] = 0.f; done[i] = 0.f; truncated[i] = 0.f; warmup_row[i] = 0.f; cost[i] = 0.f;
    if (lane.warming) {
        warmup_row[i] = 1.f;
        int next = 0;
        const auto r = rc::advance(lane.w, gait, motor, pond, rc::decision_controls, false,
            prefetch::Certified{queries + i * prefetch::capacity, counts[i], &next});
        st.substeps += r.attempted_substeps;
        lane.warming = false;
        if (lane.w.fault || !rc::ready(lane.w)) { done[i] = 1.f; return; }
        lane.needs_start = false;
        lane.decisions = 0;
        lane.attempt = 0;
        wp::stale_reset(lane.stale);
        wp::stale_update(lane.stale, pond, lane.w.pose.com_m, lane.w.motor.navigation.motion.controls);
        // Hunger and pellets for this practice swim.
        const uint32_t stream = uint32_t(i) * 65537u + lane.episode * 7919u;
        lane.food = {};
        lane.food.energy = .2f + .6f * urand(s.seed, stream, 30);
        lane.spawned = 0; lane.last_eat = -100;
        // A start already close to the bank is not a close call of the policy's making.
        lane.close = tail::shoreline_clearance_m(pond, lane.w.motor.navigation.motion.body, lane.w.pose) < s.close_m;
        lane.has_food = urand(s.seed, stream, 31) < s.food_fraction;
        if (lane.has_food) {
            const int n = s.min_pellets + min(s.max_pellets_practice - s.min_pellets, int(urand(s.seed, stream, 32) * (s.max_pellets_practice - s.min_pellets + 1)));
            for (int k = 0; k < n; ++k) spawn_pellet(lane, i, pond, s, live);
        }
        ++st.starts;
        return;
    }
    // What the creature sensed when it chose (before the choice moves its held heading).
    float sensed[food::food_inputs]; food::observe_food(lane.w, lane.food, sensed);
    if (!wp::accept(lane.w, action[i])) {
        lane.w.fault = rc::InvalidUse;
    } else {
        int next = 0;
        const auto head_before = food::head_m(lane.w);
        const auto r = rc::advance(lane.w, gait, motor, pond, rc::decision_controls, false,
            prefetch::Certified{queries + i * prefetch::capacity, counts[i], &next});
        // The swimming chooser is frozen, so its exploration rewards are left out:
        // the food circuit is paid for food and charged for coming close to or
        // stopping at the bank. Its stale map still updates (it is sensed).
        wp::stale_update(lane.stale, pond, lane.w.pose.com_m, lane.w.motor.navigation.motion.controls);
        float shaped = 0.f;
        if (!lane.w.fault) {
            const double clear = tail::shoreline_clearance_m(pond, lane.w.motor.navigation.motion.body, lane.w.pose);
            if (s.margin_cost > 0.f && clear < s.margin_m) shaped -= s.margin_cost * float(1. - fmax(clear, 0.) / s.margin_m);
            const bool close = clear < s.close_m;
            if (close && !lane.close) { cost[i] = s.close_cost; st.cost += s.close_cost; ++st.close_calls; }
            lane.close = close;
        }
        if (lane.w.fault == rc::Clearance || lane.w.fault == rc::PoseEnvelope || lane.w.fault == rc::CueUnavailable)
            shaped -= s.fault_cost;
        // Hunger: energy runs down; eating restores it. Eating pays eat_reward,
        // more when hungry (0.5x full, 1.5x empty).
        float food_reward = 0.f;
        if (!lane.w.fault) {
            const auto head_after = food::head_m(lane.w);
            if (s.align > 0.f && lane.has_food && lane.food.count) {
                // Potential-based shaping on facing the nearest pellet: the held heading's
                // cosine to it (weighted by smell, so near pellets matter more), measured
                // before the choice and after the swim, before any bite.
                float after[food::food_inputs]; food::observe_food(lane.w, lane.food, after);
                food_reward += s.align * (after[1] * after[5] - sensed[1] * sensed[5]); // undiscounted: the choice is paid at once
            }
            for (int k = 0; k < lane.food.count; ++k) lane.since_spawn_s[k] += decision_s;
            food::sink(lane.food, decision_s);
            // eat() swaps eaten pellets out; keep their waiting times aligned.
            for (int k = 0; k < lane.food.count;) {
                if (food::segment_distance(head_before, head_after, lane.food.items[k].p) < food::eat_radius_m) {
                    st.reach_s += lane.since_spawn_s[k]; ++st.eaten; lane.last_eat = lane.decisions;
                    const float before = lane.food.energy;
                    lane.food.energy = fminf(1.f, lane.food.energy + food::pellet_energy);
                    food_reward += s.eat_reward * (1.5f - before);
                    --lane.food.count;
                    lane.food.items[k] = lane.food.items[lane.food.count];
                    lane.since_spawn_s[k] = lane.since_spawn_s[lane.food.count];
                } else ++k;
            }
            lane.food.energy = fmaxf(0.f, lane.food.energy - food::energy_drain_per_s * decision_s);
            if (lane.has_food) { // practice pellets the creature has left behind are cleared away
                for (int k = 0; k < lane.food.count;) {
                    auto d = lane.food.items[k].p - head_after; d.y = 0.f;
                    if (lane.since_spawn_s[k] > s.pellet_life_s || physics::norm(d) > .60f) {
                        --lane.food.count;
                        lane.food.items[k] = lane.food.items[lane.food.count];
                        lane.since_spawn_s[k] = lane.since_spawn_s[lane.food.count];
                    } else ++k;
                }
            }
            if (lane.has_food) { // keep pellets coming in a food swim
                const int want = s.min_pellets + int(lane.episode % unsigned(s.max_pellets_practice - s.min_pellets + 1));
                while (lane.food.count < want && lane.spawned < 64) spawn_pellet(lane, i, pond, s, live);
            }
            if (lane.has_food) {
                ++st.food_decisions;
                st.pellets_sum += lane.food.count;
                float best = 1e9f, dy = 0.f;
                for (int k = 0; k < lane.food.count; ++k) {
                    auto d = lane.food.items[k].p - head_after; const float y = d.y; d.y = 0.f;
                    const float flat = physics::norm(d);
                    if (flat < best) { best = flat; dy = y; }
                }
                if (lane.food.count) { st.nearest_flat_sum += best; st.nearest_dy_sum += fabsf(dy); }
                // Hovering: close over (or under) out-of-reach food while nothing reachable is near.
                bool high_low = false, reachable_near = false;
                for (int k = 0; k < lane.food.count; ++k) {
                    auto d = lane.food.items[k].p - head_after; const float y = fabsf(d.y); d.y = 0.f;
                    if (physics::norm(d) > .10f) continue;
                    if (y > food::eat_radius_m) high_low = true; else reachable_near = true;
                }
                st.hover += high_low && !reachable_near;
            }
        }
        shaped += food_reward;
        reward[i] = shaped;
        st.substeps += r.attempted_substeps;
        st.reward += shaped; st.food_reward += food_reward;
    }
    ++lane.decisions;
    if (lane.w.fault) {
        done[i] = 1.f;
        cost[i] = 1.f; st.cost += 1.f;
        if (lane.w.fault == rc::Clearance) {
            ++st.clearance;
            if (lane.has_food) {
                ++st.stop_food;
                st.stop_after_bite += lane.decisions - lane.last_eat <= 10;
                st.stop_fast += action[i] >= wp::commit_offsets;
                const auto head = food::head_m(lane.w); float best = 1e9f, dy = 0.f;
                for (int k = 0; k < lane.food.count; ++k) { auto d = lane.food.items[k].p - head; const float y = d.y; d.y = 0.f; const float f = physics::norm(d); if (f < best) { best = f; dy = fabsf(y); } }
                if (lane.food.count) { st.stop_near_mm += 1000.f * best; st.stop_dy_mm += 1000.f * dy; }
            }
        } else ++st.other_faults;
    } else if (lane.decisions >= s.episode_decisions) {
        done[i] = 1.f; truncated[i] = 1.f; ++st.time_limits;
        float out[wp::inputs];
        wp::observe(lane.w, lane.stale, pond, out);
        float* o = final_obs + size_t(i) * food::inputs;
        for (int k = 0; k < wp::inputs; ++k) o[k] = out[k];
        food::observe_food(lane.w, lane.food, o + wp::inputs);
    }
    if (done[i] != 0.f) { lane.needs_start = true; ++lane.episode; }
}

// Constrained PPO: the food circuit follows the reward advantage minus lambda times the
// danger advantage, each standardized first, so lambda alone sets how much caution matters.
__global__ void combine_advantages(float* advantages, const float* cost_adv, const float* r_stats, const float* c_stats, float weight) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows) return;
    const float ar = (advantages[i] - r_stats[0]) / (r_stats[1] + 1e-8f);
    const float ac = (cost_adv[i] - c_stats[0]) / (c_stats[1] + 1e-8f);
    advantages[i] = (ar - weight * ac) / (1.f + weight);
}
__global__ void gather_rows(rl::Permutation perm, int first, int count, const float* in, float* out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) out[i] = in[rl::permute(perm, uint32_t(first + i))];
}
// Squared-error gradient for the danger critic.
__global__ void value_grad(const float* v, const float* target, int n, float* d) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) d[i] = (v[i] - target[i]) / float(n);
}

__global__ void mask_warmups(const float* warmup_row, float* advantages) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < rows && warmup_row[i] != 0.f) advantages[i] = 0.f;
}
__global__ void keep_truncated(const float* truncated, const float* critic_out, float* final_values) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= worlds) return;
    final_values[i] = truncated[i] != 0.f ? critic_out[i] : 0.f;
}
__global__ void copy_values(const float* critic_out, float* values) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < worlds) values[i] = critic_out[i];
}
// Mirror-symmetric chooser: rows [x; mirror(x)], logits averaged with the
// mirror's logits for the mirrored action, gradient split back to both.
__global__ void mirror_pair(const float* in, int n, float* out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * food::inputs) return;
    const int r = i / food::inputs, k = i % food::inputs;
    float sign; const int src = food::mirror_source(k, sign);
    out[i] = in[i];
    out[size_t(n + r) * food::inputs + k] = sign * in[size_t(r) * food::inputs + src];
}
// Split mirrored full observations into the swimming chooser's inputs and the
// food circuit's inputs (both contiguous, as the networks expect).
__global__ void split_obs(const float* pair, int rows2, float* base_obs, float* module_obs) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows2) return;
    const float* x = pair + size_t(r) * food::inputs;
    for (int k = 0; k < wp::inputs; ++k) base_obs[size_t(r) * wp::inputs + k] = x[k];
    food::module_input(x, module_obs + size_t(r) * food::module_inputs);
}
// Swimming logits plus the food circuit's, scaled by food::module_gain.
__global__ void add_logits(const float* a, const float* b, int rows, float* out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < rows * wp::actions) out[i] = a[i] + food::module_gain * b[i];
}
// The circuit's logits enter scaled by module_gain, so their gradients are too.
__global__ void scale_by_gain(float* d, int rows) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < rows * wp::actions) d[i] *= food::module_gain;
}
__global__ void scale_values(float* x, int count, float k) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) x[i] *= k;
}
__global__ void symmetrize(const float* f, int n, float* out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * wp::actions) return;
    const int r = i / wp::actions, a = i % wp::actions;
    out[i] = .5f * (f[i] + f[size_t(n + r) * wp::actions + wp::mirror_action(a)]);
}
__global__ void split_grad(const float* d, int n, float* d2) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * wp::actions) return;
    const int r = i / wp::actions, a = i % wp::actions;
    d2[i] = .5f * d[i];
    d2[size_t(n + r) * wp::actions + wp::mirror_action(a)] = .5f * d[i];
}

void check_launch() { CUDA_CHECK_THROW(cudaGetLastError()); }

template<class T> std::vector<T> download(const device_ptr<T>& p, size_t n) {
    std::vector<T> h(n);
    CUDA_CHECK_THROW(cudaMemcpy(h.data(), p.get(), n * sizeof(T), cudaMemcpyDeviceToHost));
    return h;
}

// Reads the live situation Godot writes. Lines:
//   learn 0|1
//   creature x y z heading_rad
//   pellet x y z     (up to max_pellets)
// A missing or half-written file keeps the previous situation.
bool read_live(const fs::path& path, Live& live, bool& learn) {
    std::ifstream in(path);
    if (!in) return false;
    Live next{}; bool next_learn = learn; std::string line; bool complete = false;
    while (std::getline(in, line)) {
        std::istringstream row(line); std::string key; row >> key;
        if (key == "learn") row >> next_learn;
        else if (key == "creature") { row >> next.com.x >> next.com.y >> next.com.z >> next.heading_rad; next.creature = bool(row); }
        else if (key == "pellet" && next.pellets < food::max_pellets) {
            physics::V p; float rest = 0; row >> p.x >> p.y >> p.z >> rest;
            if (row) { next.pellet[next.pellets] = p; next.rest_y[next.pellets] = fminf(rest, p.y); ++next.pellets; }
        } else if (key == "end") complete = true;
    }
    if (!complete) return false;
    live = next; learn = next_learn;
    return true;
}

// The learner's state: the food circuit, both critics, their Adam moments and the danger weight.
constexpr uint32_t state_version = 5; // 5: food senses version 4
void save_state(const fs::path& path, const std::vector<float>& base, const nn::GpuMlp& module, const nn::GpuMlp& critic,
                const nn::GpuAdam& module_adam, const nn::GpuAdam& critic_adam, const nn::GpuMlp& danger,
                const nn::GpuAdam& danger_adam, float danger_weight, int round) {
    cudarl::checkpoint::Writer out;
    out.value<uint32_t>(0x53444f46); out.value(state_version); out.value(round);
    out.array(base); out.array(module.get_params()); out.array(critic.get_params());
    module_adam.save(out); critic_adam.save(out);
    out.value(danger_weight); out.array(danger.get_params()); danger_adam.save(out);
    cudarl::checkpoint::write_atomic(path.string(), out.data);
}
} // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 7) throw std::runtime_error(
            "Usage: GAIT MOTOR STARTS72 STARTS75 STARTS80 OUTPUT [--base-state WHOLE_POND_STATE | --resume FOOD_STATE] "
            "[--live DIR] [--rounds N] [--align W] [--eat-reward R] [--actor-lr LR] [--entropy E] [--gamma G] "
            "[--fault-cost C] [--margin-cost C] [--cost-target-per-h D (1.5; 0 = off)] [--close-cost C] [--close-mm D] [--danger-base WHOLE_POND_COST] [--danger-weight W] [--danger-weight-lr LR] [--margin-mm D] [--food-fraction F] [--reachable F] [--pellet-life S] [--max-pellets N] [--near-min-mm D] [--near-max-mm D] [--seed S]");
        const fs::path output = fs::u8path(argv[6]);
        Settings settings;
        fs::path base_state, resume, live_dir, danger_base;
        float danger_weight = 1.f, danger_weight_lr = .02f; bool weight_given = false;
        int max_rounds = 0; // 0: until stopped
        for (int a = 7; a + 1 < argc; a += 2) {
            const std::string key = argv[a];
            if (key == "--base-state") base_state = fs::u8path(argv[a + 1]);
            else if (key == "--resume") resume = fs::u8path(argv[a + 1]);
            else if (key == "--live") live_dir = fs::u8path(argv[a + 1]);
            else if (key == "--rounds") max_rounds = std::stoi(argv[a + 1]);
            else if (key == "--align") settings.align = std::stof(argv[a + 1]);
            else if (key == "--eat-reward") settings.eat_reward = std::stof(argv[a + 1]);
            else if (key == "--actor-lr") settings.actor_lr = std::stof(argv[a + 1]);
            else if (key == "--entropy") settings.entropy = std::stof(argv[a + 1]);
            else if (key == "--food-fraction") settings.food_fraction = std::stof(argv[a + 1]);
            else if (key == "--reachable") settings.reachable_fraction = std::stof(argv[a + 1]);
            else if (key == "--max-pellets") settings.max_pellets_practice = std::min(food::max_pellets, std::max(settings.min_pellets, std::stoi(argv[a + 1])));
            else if (key == "--pellet-life") settings.pellet_life_s = std::stof(argv[a + 1]);
            else if (key == "--near-min-mm") settings.near_min_m = std::stof(argv[a + 1]) / 1000.f;
            else if (key == "--near-max-mm") settings.near_max_m = std::stof(argv[a + 1]) / 1000.f;
            else if (key == "--gamma") settings.gamma = std::stof(argv[a + 1]);
            else if (key == "--fault-cost") settings.fault_cost = std::stof(argv[a + 1]);
            else if (key == "--margin-cost") settings.margin_cost = std::stof(argv[a + 1]);
            else if (key == "--margin-mm") settings.margin_m = std::stof(argv[a + 1]) / 1000.f;
            else if (key == "--cost-target-per-h") settings.cost_target_per_h = std::stof(argv[a + 1]);
            else if (key == "--close-cost") settings.close_cost = std::stof(argv[a + 1]);
            else if (key == "--close-mm") settings.close_m = std::stof(argv[a + 1]) / 1000.f;
            else if (key == "--danger-base") danger_base = fs::u8path(argv[a + 1]);
            else if (key == "--danger-weight") { danger_weight = std::stof(argv[a + 1]); weight_given = true; }
            else if (key == "--danger-weight-lr") danger_weight_lr = std::stof(argv[a + 1]);
            else if (key == "--seed") settings.seed = uint32_t(std::stoul(argv[a + 1]));
            else throw std::runtime_error("Unknown option " + key);
        }
        if (base_state.empty() == resume.empty()) throw std::runtime_error("Pass exactly one of --base-state or --resume");
        fs::create_directories(output);

        const auto gait = tail::read_navigation_weights(argv[1], tail::NavigationMode::Gait);
        auto model = tail::steering::read_model(argv[2]);
        tail::steering::Config config{}; config.study = tail::steering::Study::Rate; config.material = model.material;
        auto packed = model.weights; packed.insert(packed.end(), model.frozen_skip.begin(), model.frozen_skip.end());
        std::vector<tail::NavigationWorld> starts;
        for (int d = 0; d < depths; ++d) {
            auto rows_d = tail::read_navigation_worlds(argv[3 + d]);
            if (rows_d.size() != phases) throw std::runtime_error("Expected 12 archived phases per depth");
            starts.insert(starts.end(), rows_d.begin(), rows_d.end());
        }
        for (int r = 0; r < int(starts.size()); ++r)
            if (-1000.f * tail::snapshot(starts[r].motion.body).com_m.y >= 84.f) settings.deep_rows[settings.deep_count++] = r;

        size_t stack = 0; CUDA_CHECK_THROW(cudaDeviceGetLimit(&stack, cudaLimitStackSize));
        CUDA_CHECK_THROW(cudaDeviceSetLimit(cudaLimitStackSize, std::max(stack, size_t{32768})));
        cudaStream_t stream = nullptr;
        device_ptr<float> d_gait(gait.size()), d_motor(packed.size());
        device_ptr<tail::NavigationWorld> d_starts(starts.size());
        CUDA_CHECK_THROW(cudaMemcpy(d_gait.get(), gait.data(), gait.size() * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK_THROW(cudaMemcpy(d_motor.get(), packed.data(), packed.size() * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK_THROW(cudaMemcpy(d_starts.get(), starts.data(), starts.size() * sizeof(tail::NavigationWorld), cudaMemcpyHostToDevice));

        device_ptr<Lane> lanes(worlds);
        { std::vector<Lane> init(worlds); CUDA_CHECK_THROW(cudaMemcpy(lanes.get(), init.data(), worlds * sizeof(Lane), cudaMemcpyHostToDevice)); }
        device_ptr<Stats> stats(worlds);
        constexpr int I = food::inputs, A = wp::actions;
        device_ptr<float> obs(size_t(rows) * I), final_obs(size_t(worlds) * I);
        device_ptr<float> logits(size_t(rows) * A), logp(rows), values(rows), reward(rows), done(rows),
            truncated(rows), final_values(rows), last_values(worlds), advantages(rows), returns(rows), adv_stats(2);
        device_ptr<float> cost(rows), cost_values(rows), final_costs(rows), last_costs(worlds), cost_adv(rows), cost_ret(rows),
            cost_stats(2), mb_cost_ret(batch_size), dcost(batch_size);
        device_ptr<int> act(rows);
        device_ptr<float> warmup_row(rows);
        device_ptr<float> mb_obs(size_t(batch_size) * I), mb_logp(batch_size), mb_adv(batch_size),
            mb_ret(batch_size), dlogits(size_t(batch_size) * A), dvalues(batch_size), row_stats(batch_size * 8),
            ppo_stats(rl::kPpoStats);
        device_ptr<int> mb_act(batch_size);
        device_ptr<prefetch::Query> queries(size_t(worlds) * prefetch::capacity);
        device_ptr<int> query_counts(worlds);
        CUDA_CHECK_THROW(cudaMemset(final_obs.get(), 0, size_t(worlds) * I * 4));

        const int max_batch = std::max(worlds, batch_size);
        constexpr int MI = food::module_inputs;
        device_ptr<float> pair_obs(size_t(2) * max_batch * I), pair_logits(size_t(2) * max_batch * A), sym_logits(size_t(max_batch) * A),
            base_obs(size_t(2) * max_batch * wp::inputs), module_obs(size_t(2) * max_batch * MI), pair_sum(size_t(2) * max_batch * A);
        // The swimming chooser (frozen) and the food circuit (trained).
        nn::GpuMlp base(wp::actor_spec(), 2 * max_batch, settings.seed ^ 0xba5eu);
        nn::GpuMlp actor(food::module_spec(), 2 * max_batch, settings.seed ^ 0xa11ceu);
        std::vector<float> base_params;
        nn::GpuMlp critic(food::critic_spec(), max_batch, settings.seed ^ 0xc0ffeeu);
        nn::AdamConfig actor_config, critic_config;
        actor_config.lr = settings.actor_lr; actor_config.max_grad_norm = .5f;
        critic_config.lr = 1e-3f; critic_config.max_grad_norm = .5f;
        nn::GpuAdam actor_adam(actor.num_params(), actor_config), critic_adam(critic.num_params(), critic_config);
        // The danger critic: expected discounted bank danger (about 40 s ahead) under the current policy.
        nn::GpuMlp danger(food::critic_spec(), max_batch, settings.seed ^ 0xda1a6e5u);
        nn::GpuAdam danger_adam(danger.num_params(), critic_config);
        constexpr float danger_gamma = .98f;
        const bool constrained = settings.cost_target_per_h > 0.f;
        { auto d = danger.get_params(); const auto spec = food::critic_spec(); for (int k = spec.weight_offset(2); k < spec.num_params(); ++k) d[k] = 0.f; danger.set_params(d); }
        int round = 0;
        if (!resume.empty()) {
            auto bytes = cudarl::checkpoint::read(resume.string()); cudarl::checkpoint::Reader in{bytes};
            if (in.value<uint32_t>() != 0x53444f46 || in.value<uint32_t>() != state_version) throw std::runtime_error("Not a version-5 food learner state");
            round = in.value<int>();
            base_params = in.array<float>(base.num_params());
            actor.set_params(in.array<float>(actor.num_params()));
            critic.set_params(in.array<float>(critic.num_params()));
            actor_adam.load(in); critic_adam.load(in);
            const float saved_weight = in.value<float>();
            danger.set_params(in.array<float>(danger.num_params())); danger_adam.load(in); in.finish();
            if (!weight_given) danger_weight = saved_weight;
        } else {
            // The installed mirror-symmetric whole-pond training state: actor and
            // critic gain zero columns for the food senses; Adam starts fresh.
            auto bytes = cudarl::checkpoint::read(base_state.string()); cudarl::checkpoint::Reader in{bytes};
            if (in.value<uint32_t>() != 0x53505057 || in.value<uint32_t>() != wp::mirror_version) throw std::runtime_error("--base-state must be a version-5 whole-pond state");
            (void)in.value<int>();
            base_params = in.array<float>(wp::actor_spec().num_params());
            actor.set_params(food::fresh_module(settings.seed ^ 0xf00du));
            // The critic keeps the swimming critic's sensing layers but predicts food
            // value from zero (its output layer starts at zero).
            auto c = food::expand(in.array<float>(wp::critic_spec().num_params()), wp::inputs, 1);
            { const auto spec = food::critic_spec(); for (int k = spec.weight_offset(2); k < spec.num_params(); ++k) c[k] = 0.f; }
            critic.set_params(c);
            if (!danger_base.empty()) {
                // The swimming chooser's own danger critic (constrained whole-pond training),
                // with zero columns for the food senses; its weight carries over too.
                // Two file kinds: CP2's raw cost-NNNN.bin (its weight, then the critic's parameters)
                // and the checksummed "WPDC" version-1 danger file (weight, parameters, Adam state).
                // Only the critic carries over; the food circuit's weight starts at --danger-weight.
                const size_t n = wp::critic_spec().num_params();
                std::vector<float> params;
                std::ifstream in(danger_base, std::ios::binary);
                std::vector<float> raw(1 + n);
                if (in.read(reinterpret_cast<char*>(raw.data()), std::streamsize(raw.size() * 4)) && in.peek() == EOF) {
                    params.assign(raw.begin() + 1, raw.end());
                } else {
                    auto bytes = cudarl::checkpoint::read(danger_base.string()); cudarl::checkpoint::Reader dc{bytes};
                    if (dc.value<uint32_t>() != 0x43445057u || dc.value<uint32_t>() != 1u)
                        throw std::runtime_error("--danger-base: neither a raw nor a version-1 WPDC whole-pond danger critic");
                    (void)dc.value<float>();
                    params = dc.array<float>(n);
                }
                for (float v : params) if (!std::isfinite(v)) throw std::runtime_error("--danger-base: non-finite value");
                danger.set_params(food::expand(params, wp::inputs, 1));
            }
        }
        base.set_params(base_params);
        actor_adam.set_learning_rate(settings.actor_lr);
        { // the food mirror map must be its own inverse
            for (int k = 0; k < I; ++k) { float s1, s2; const int j = food::mirror_source(k, s1);
                if (food::mirror_source(j, s2) != k || s1 != s2) throw std::runtime_error("Food mirror map is not an involution"); }
        }
        const auto actor_logits = [&](const float* x, int n) -> const float* {
            mirror_pair<<<(n * I + 255) / 256, 256, 0, stream>>>(x, n, pair_obs.get()); check_launch();
            split_obs<<<(2 * n + 127) / 128, 128, 0, stream>>>(pair_obs.get(), 2 * n, base_obs.get(), module_obs.get()); check_launch();
            base.forward(base_obs.get(), 2 * n, stream);
            actor.forward(module_obs.get(), 2 * n, stream);
            add_logits<<<(2 * n * A + 255) / 256, 256, 0, stream>>>(base.output(), actor.output(), 2 * n, pair_sum.get()); check_launch();
            symmetrize<<<(n * A + 255) / 256, 256, 0, stream>>>(pair_sum.get(), n, sym_logits.get()); check_launch();
            return sym_logits.get();
        };
        const rl::PpoCoefficients coefficients{.20f, settings.entropy, .50f};
        const auto publish = [&](int r) {
            food::write_actor((output / "actor-live.bin").string(), {base_params, actor.get_params(), uint32_t(r)});
        };
        publish(round);

        std::ofstream progress(output / "progress.csv", std::ios::app);
        progress << "round,wall_s,learning,live_pellets,mean_decision_reward,food_reward_per_decision,pellets_eaten,"
                    "pellets_per_practice_hour,mean_reach_s,starts,clearance_stops,other_faults,substeps,"
                    "policy_loss,value_loss,entropy,approx_kl,clip_fraction\n" << std::setprecision(6);
        Live live{}; bool learn = live_dir.empty();
        const auto begin = std::chrono::steady_clock::now();
        const int blocks = (worlds + lane_threads - 1) / lane_threads;
        unsigned long long total_eaten = 0; double total_food_hours = 0;
        for (int done_rounds = 0; max_rounds == 0 || done_rounds < max_rounds;) {
            if (!live_dir.empty()) {
                read_live(live_dir / "situation.txt", live, learn);
                if (fs::exists(live_dir / "stop")) break;
                if (!learn) { std::this_thread::sleep_for(std::chrono::milliseconds(250)); continue; }
            }
            CUDA_CHECK_THROW(cudaMemset(stats.get(), 0, worlds * sizeof(Stats)));
            for (int t = 0; t < decisions; ++t) {
                place_lanes<<<worlds, 32, 0, stream>>>(lanes.get(), d_starts.get(), model.kind, config, larger_pond, settings, live, stats.get()); check_launch();
                float* o = obs.get() + size_t(t) * worlds * I;
                observe_lanes<<<blocks, lane_threads, 0, stream>>>(lanes.get(), larger_pond, o); check_launch();
                const float* rollout_logits = actor_logits(o, worlds);
                CUDA_CHECK_THROW(cudaMemcpyAsync(logits.get() + size_t(t) * worlds * A, rollout_logits, size_t(worlds) * A * 4, cudaMemcpyDeviceToDevice, stream));
                critic.forward(o, worlds, stream);
                copy_values<<<(worlds + 255) / 256, 256, 0, stream>>>(critic.output(), values.get() + t * worlds); check_launch();
                if (constrained) {
                    danger.forward(o, worlds, stream);
                    copy_values<<<(worlds + 255) / 256, 256, 0, stream>>>(danger.output(), cost_values.get() + t * worlds); check_launch();
                }
                rl::sample_actions(logits.get() + size_t(t) * worlds * A, worlds, A, settings.seed,
                    uint32_t(round * decisions + t), false, act.get() + t * worlds, logp.get() + t * worlds, stream);
                draft_lanes<<<blocks, lane_threads, 0, stream>>>(lanes.get(), act.get() + t * worlds, d_gait.get(), d_motor.get(), larger_pond, queries.get(), query_counts.get()); check_launch();
                certify_queries<<<dim3(prefetch::capacity / 32, worlds), 32, 0, stream>>>(queries.get(), query_counts.get(), larger_pond); check_launch();
                step_lanes<<<blocks, lane_threads, 0, stream>>>(lanes.get(), act.get() + t * worlds, d_gait.get(), d_motor.get(), larger_pond,
                    settings, live, reward.get() + t * worlds, done.get() + t * worlds, truncated.get() + t * worlds, cost.get() + t * worlds, final_obs.get(), stats.get(),
                    queries.get(), query_counts.get(), warmup_row.get() + t * worlds); check_launch();
                critic.forward(final_obs.get(), worlds, stream);
                keep_truncated<<<(worlds + 255) / 256, 256, 0, stream>>>(truncated.get() + t * worlds, critic.output(), final_values.get() + t * worlds); check_launch();
                if (constrained) {
                    danger.forward(final_obs.get(), worlds, stream);
                    keep_truncated<<<(worlds + 255) / 256, 256, 0, stream>>>(truncated.get() + t * worlds, danger.output(), final_costs.get() + t * worlds); check_launch();
                }
            }
            observe_lanes<<<blocks, lane_threads, 0, stream>>>(lanes.get(), larger_pond, final_obs.get()); check_launch();
            critic.forward(final_obs.get(), worlds, stream);
            copy_values<<<(worlds + 255) / 256, 256, 0, stream>>>(critic.output(), last_values.get()); check_launch();
            rl::compute_gae(decisions, worlds, reward.get(), values.get(), done.get(), truncated.get(), final_values.get(),
                last_values.get(), settings.gamma, lambda, advantages.get(), returns.get(), stream);
            if (constrained) {
                danger.forward(final_obs.get(), worlds, stream);
                copy_values<<<(worlds + 255) / 256, 256, 0, stream>>>(danger.output(), last_costs.get()); check_launch();
                rl::compute_gae(decisions, worlds, cost.get(), cost_values.get(), done.get(), truncated.get(), final_costs.get(),
                    last_costs.get(), danger_gamma, lambda, cost_adv.get(), cost_ret.get(), stream);
                rl::mean_std(advantages.get(), rows, adv_stats.get(), stream);
                rl::mean_std(cost_adv.get(), rows, cost_stats.get(), stream);
                combine_advantages<<<(rows + 255) / 256, 256, 0, stream>>>(advantages.get(), cost_adv.get(), adv_stats.get(),
                    cost_stats.get(), danger_weight); check_launch();
            }
            mask_warmups<<<(rows + 255) / 256, 256, 0, stream>>>(warmup_row.get(), advantages.get()); check_launch();
            rl::mean_std(advantages.get(), rows, adv_stats.get(), stream);
            // Diagnostic: do the rollout's choices turn toward the nearest pellet?
            // sign(pellet sideways) x (P(turn left) - P(turn right)) over rows with a pellet off-axis.
            double toward = 0, turning = 0; int toward_rows = 0;
            {
                CUDA_CHECK_THROW(cudaStreamSynchronize(stream));
                const auto h = download(obs, size_t(rows) * I);
                const auto lg = download(logits, size_t(rows) * A);
                for (int r = 0; r < rows; ++r) {
                    const float* f = h.data() + size_t(r) * I + wp::inputs;
                    if (f[0] < .5f || std::fabs(f[2]) < .3f) continue;
                    const float* l = lg.data() + size_t(r) * A;
                    float m = l[0]; for (int a = 1; a < A; ++a) m = std::max(m, l[a]);
                    double z = 0, left = 0, right = 0;
                    for (int a = 0; a < A; ++a) {
                        const double e = std::exp(double(l[a] - m)); z += e;
                        const float deg = wp::commit_offset_deg(a);
                        if (deg > 0) left += e; else if (deg < 0) right += e;
                    }
                    toward += (f[2] > 0 ? 1. : -1.) * (left - right) / z; turning += (left + right) / z; ++toward_rows;
                }
                if (toward_rows) { toward /= toward_rows; turning /= toward_rows; }
            }
            std::array<double, rl::kPpoStats> totals{};
            int minibatches = 0;
            for (int epoch = 0; epoch < epochs; ++epoch) {
                const auto perm = rl::make_permutation(rows, settings.seed ^ uint32_t(round * 131 + epoch));
                for (int first = 0; first < rows; first += batch_size) {
                    rl::gather_minibatch(perm, first, batch_size, I, obs.get(), act.get(), logp.get(), advantages.get(), returns.get(),
                        mb_obs.get(), mb_act.get(), mb_logp.get(), mb_adv.get(), mb_ret.get(), stream);
                    const float* mb_logits = actor_logits(mb_obs.get(), batch_size);
                    critic.forward(mb_obs.get(), batch_size, stream);
                    CUDA_CHECK_THROW(cudaMemsetAsync(ppo_stats.get(), 0, rl::kPpoStats * 4, stream));
                    rl::ppo_loss_grad(mb_logits, critic.output(), batch_size, A, mb_act.get(), mb_logp.get(), mb_adv.get(), mb_ret.get(),
                        adv_stats.get(), coefficients, dlogits.get(), dvalues.get(), row_stats.get(), ppo_stats.get(), stream);
                    actor.zero_grad(stream); critic.zero_grad(stream);
                    split_grad<<<(batch_size * A + 255) / 256, 256, 0, stream>>>(dlogits.get(), batch_size, pair_logits.get()); check_launch();
                    scale_by_gain<<<(2 * batch_size * A + 255) / 256, 256, 0, stream>>>(pair_logits.get(), 2 * batch_size); check_launch();
                    actor.backward(pair_logits.get(), 2 * batch_size, nullptr, stream);
                    critic.backward(dvalues.get(), batch_size, nullptr, stream);
                    actor_adam.step(actor.params(), actor.grads(), stream);
                    critic_adam.step(critic.params(), critic.grads(), stream);
                    if (constrained) {
                        gather_rows<<<(batch_size + 255) / 256, 256, 0, stream>>>(perm, first, batch_size, cost_ret.get(), mb_cost_ret.get()); check_launch();
                        danger.forward(mb_obs.get(), batch_size, stream);
                        value_grad<<<(batch_size + 255) / 256, 256, 0, stream>>>(danger.output(), mb_cost_ret.get(), batch_size, dcost.get()); check_launch();
                        danger.zero_grad(stream);
                        danger.backward(dcost.get(), batch_size, nullptr, stream);
                        danger_adam.step(danger.params(), danger.grads(), stream);
                    }
                    const auto s = download(ppo_stats, rl::kPpoStats);
                    for (int k = 0; k < rl::kPpoStats; ++k) totals[k] += s[k] / batch_size;
                    ++minibatches;
                }
            }
            CUDA_CHECK_THROW(cudaStreamSynchronize(stream));
            ++round; ++done_rounds;
            publish(round);
            const auto host = download(stats, worlds);
            Stats sum{};
            for (const auto& s : host) {
                sum.substeps += s.substeps; sum.starts += s.starts; sum.failed_starts += s.failed_starts;
                sum.clearance += s.clearance; sum.other_faults += s.other_faults; sum.time_limits += s.time_limits;
                sum.stop_food += s.stop_food; sum.stop_after_bite += s.stop_after_bite; sum.stop_fast += s.stop_fast; sum.stop_near_mm += s.stop_near_mm; sum.stop_dy_mm += s.stop_dy_mm;
                sum.eaten += s.eaten; sum.food_decisions += s.food_decisions; sum.reach_s += s.reach_s;
                sum.reward += s.reward; sum.food_reward += s.food_reward; sum.cost += s.cost; sum.close_calls += s.close_calls; sum.hover += s.hover;
                sum.pellets_sum += s.pellets_sum; sum.nearest_flat_sum += s.nearest_flat_sum; sum.nearest_dy_sum += s.nearest_dy_sum;
            }
            const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
            const double food_hours = sum.food_decisions * decision_s / 3600.;
            total_eaten += sum.eaten; total_food_hours += food_hours;
            const double per_hour = food_hours > 0 ? sum.eaten / food_hours : 0.;
            const double reach = sum.eaten ? sum.reach_s / sum.eaten : 0.;
            const double danger_per_h = sum.cost / (double(rows) * decision_s / 3600.);
            if (constrained && learn) // dual ascent: raise the danger weight while danger runs above target, relax it below
                danger_weight = float(std::clamp(danger_weight + danger_weight_lr * (danger_per_h - settings.cost_target_per_h) / settings.cost_target_per_h, 0., 20.));
            progress << round << ',' << wall << ',' << learn << ',' << live.pellets << ',' << sum.reward / rows << ','
                     << sum.food_reward / rows << ',' << sum.eaten << ',' << per_hour << ',' << reach << ',' << sum.starts << ','
                     << sum.clearance << ',' << sum.other_faults << ',' << sum.substeps;
            for (int k = 0; k < rl::kPpoStats; ++k) progress << ',' << totals[k] / minibatches;
            progress << std::endl;
            {   // status for the Mind panel, written atomically
                std::ostringstream js;
                js << std::setprecision(6) << "{\"round\":" << round << ",\"wall_s\":" << wall << ",\"worlds\":" << worlds
                   << ",\"eaten_round\":" << sum.eaten << ",\"eaten_total\":" << total_eaten
                   << ",\"pellets_per_practice_hour\":" << per_hour << ",\"mean_reach_s\":" << reach
                   << ",\"practice_hours_total\":" << total_food_hours << ",\"bank_stops_round\":" << sum.clearance
                   << ",\"entropy\":" << totals[2] / minibatches << "}\n";
                { std::ofstream tmp(output / "status.json.tmp", std::ios::trunc); tmp << js.str(); }
                std::error_code ec; fs::rename(output / "status.json.tmp", output / "status.json", ec);
            }
            std::cout << "round " << round << " wall " << std::fixed << std::setprecision(1) << wall << "s eaten " << sum.eaten
                      << " (" << std::setprecision(1) << per_hour << "/practice-h, reach " << reach << " s) food reward/decision "
                      << std::setprecision(4) << sum.food_reward / rows << " | pellets " << std::setprecision(2) << (sum.food_decisions ? sum.pellets_sum / sum.food_decisions : 0.f)
                      << " nearest " << std::setprecision(0) << (sum.food_decisions ? 1000.f * sum.nearest_flat_sum / sum.food_decisions : 0.f)
                      << " mm dy " << (sum.food_decisions ? 1000.f * sum.nearest_dy_sum / sum.food_decisions : 0.f)
                      << " mm | hover " << std::setprecision(1) << (food_hours > 0 ? sum.hover * decision_s / 60. / food_hours : 0.) << " min/h | toward " << std::setprecision(3) << toward << " turning " << turning
                      << " | stops " << sum.clearance << " (food " << sum.stop_food << ", after bite " << sum.stop_after_bite << ", fast " << sum.stop_fast
                      << ", close calls " << sum.close_calls << ", danger " << std::setprecision(2) << danger_per_h << "/h weight " << danger_weight
                      << ", pellet " << std::setprecision(0) << sum.stop_near_mm / std::max(1u, sum.stop_food) << " mm away " << sum.stop_dy_mm / std::max(1u, sum.stop_food) << " mm off depth) | entropy " << std::setprecision(3) << totals[2] / minibatches << std::endl;
            if (round % 10 == 0) save_state(output / "state.bin", base_params, actor, critic, actor_adam, critic_adam, danger, danger_adam, danger_weight, round);
        }
        save_state(output / "state.bin", base_params, actor, critic, actor_adam, critic_adam, danger, danger_adam, danger_weight, round);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 2;
    }
}

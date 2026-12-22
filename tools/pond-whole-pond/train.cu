// Whole-pond exploration chooser: native CUDA PPO on 1,024 parallel worlds.
//
// Frozen: fitted gait, motor 88, physics, the substep clearance guard (local
// certificate) and every installed model. Trained: a new chooser actor and
// its critic, from scratch. The chooser only selects one of the existing 15
// speed/course-rate requests every 0.8 s. No scripted steering, forces,
// resets inside an episode, food, or teleports: an episode ends at a native
// fault or at its time limit, and only then does a lane get a fresh start.
#include "whole_pond.h"
#include "habitat_config.h"
#include "nn/adam.h"
#include "nn/mlp_gpu.h"
#include "rl/ppo_kernels.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace {
namespace tail = cudarl::flexible_tail;
namespace wp = tail::whole_pond;
namespace rc = tail::rate_chooser;
namespace physics = cudarl::physics;
namespace nn = cudarl::nn;
namespace rl = cudarl::rl;
namespace fs = std::filesystem;

constexpr int worlds = 1024, decisions = 16, rows = worlds * decisions;
constexpr int batch_size = 2048, epochs = 4, depths = 3, phases = 12;
constexpr int lane_threads = 8;
constexpr float gamma = .994f, lambda = .95f;
constexpr int max_start_attempts = 64;
static_assert(rows % batch_size == 0);

struct Lane {
    rc::World w;
    uint32_t episode = 0;
    int decisions = 0, depth = 0;
    bool needs_start = true, near_start = false, warming = false;
    int attempt = 0;
    int straight_run = 0; // consecutive straight (zero course-rate) decisions
    int rewinds_used = 0; // rewind restarts since this swim was placed
    int snap_count = 0; // rewind snapshots taken (ring index = snap_count % rewind_slots)
    float track_x[11] = {}, track_z[11] = {}; int track_n = 0; // COM at the last 11 decisions (path straightness)
#ifdef CUDARL_WHOLE_POND_STALE
    wp::Stale stale; // when each pond patch was last visited this episode
#endif
};

#ifdef CUDARL_WHOLE_POND_STALE
// Rewind practice: each lane keeps a ring of rewind_slots snapshots of its own swim,
// taken every rewind_every decisions (8 s). After a bank stop (or close call) the lane
// may restart from one 24-56 s earlier, where replays show the outcome is still open, and try again with freshly sampled choices. The
// restart is a real earlier state of the same swim; nothing is moved or steered.
inline constexpr int rewind_every = 10;
inline constexpr int rewind_slots = 8;
struct LaneSnapshot {
    rc::World w;
    wp::Stale stale;
    int decisions = 0, straight_run = 0;
    bool valid = false;
};
#endif

// Shared danger pool: close calls save the moment 24-56 s earlier (harvest, one slot per
// lane, written during step_lanes); commit_harvest then copies them into a ring of
// pool_slots, so step_lanes only ever reads entries from earlier launches.
inline constexpr int pool_slots = 512;
struct Pool { void* entries = nullptr; unsigned* count = nullptr; void* harvest = nullptr; int* flag = nullptr; };

struct Stats {
    unsigned long long substeps = 0, warmup_substeps = 0;
    unsigned int starts = 0, near_starts = 0, failed_starts = 0;
    unsigned int clearance = 0, other_faults = 0, time_limits = 0;
    unsigned int visits_at_end = 0, episodes_ended = 0;
    unsigned int rewinds = 0;
    unsigned int pool_starts = 0;
    float reward = 0;
    float cost = 0; // constrained PPO: summed danger cost (bank stops and close calls)
};

struct Settings {
    int episode_decisions = 750; // 600 s
    float near_fraction = .5f;
    float margin_cost = .05f, margin_m = .020f, fault_cost = 0.f;
    float entropy = .01f, actor_lr = 3e-4f;
    float start_box = .8f; // half-width of the start rectangle, as a fraction of the water radii
    float straight_bonus = 0.f; // reward per straight decision once a run reaches straight_ramp decisions
    float switch_cost = 0.f, size_cost = 0.f; // heading-commit change costs
    float cell_bonus = 0.f;
    float stale_bonus = 0.f; // visit-memory (version 4) credit per entered patch, times its staleness
    float lap_cost = 0.f; // cost per decision at 20+ recent laps per hour (quadratic below)
    bool mirror = false; // --mirror: train a mirror-symmetric (version-5) chooser
    float cross_bonus = 0.f; // --cross-bonus: reward for crossing the middle of the pond to the far side
    int rewinds = 0; // --rewinds N: after a bank stop, restart up to N times from 8-16 s earlier in the same swim
    float rewind_gap_m = 0.f; // --rewind-gap-mm: also rewind (and retry) close calls that come within this clearance of the bank
    float pool_fraction = 0.f; // --pool F: share of new swims that start from a saved pre-close-call moment
    float path_straight_bonus = 0.f; // --path-straight-bonus B: B * exp(-(turn rate / 1.5 deg/s)^2) between consecutive 4 s chords of the actual path
    float cost_target_per_h = 0.f; // --cost-target-per-h: constrained PPO (separate danger critic, self-tuning weight); 0 = off
    float close_cost = 1.f; // --close-cost: danger cost of a close call (a bank stop costs 1)
    float straight_room_m = 0.f; // --straight-room-mm R: straight credit needs R of water ahead (none under R/2)
    bool stagger = false; // spread the first episode's length so restarts do not arrive in bursts
    int straight_ramp = 10;
    float deep_fraction = 0.f; // chance a start uses one of the deep (>= 84 mm) archived rows
    int deep_count = 0, deep_rows[depths * phases]{};
    uint32_t seed = 20261219;
};

// Placement only (no physics): choose an initial condition for each lane that
// needs one. Its 0.8 s warmup then runs through the batched-proof pipeline
// below, exactly like a decision, and a lane that faults there is re-placed.
__device__ bool candidate(int index, uint32_t episode, int attempt, const tail::NavigationWorld* starts,
                          tail::steering::Kind kind, tail::steering::Config config,
                          const cudarl::pond_geometry_v1::Parameters pond, Settings s, rc::World& w) {
    const uint32_t stream = uint32_t(index) * 65537u + episode * 7919u;
    const bool near_start = cudarl::rng::uniform(s.seed, stream, 0) < s.near_fraction;
    const int depth = int(cudarl::rng::uniform(s.seed, stream, 1) * depths) % depths;
    const uint32_t k = 8 + attempt * 8;
    const int phase = int(cudarl::rng::uniform(s.seed, stream, k) * phases) % phases;
    const bool deep = s.deep_count > 0 && cudarl::rng::uniform(s.seed, stream, 2) < s.deep_fraction;
    const auto& source = deep ? starts[s.deep_rows[int(cudarl::rng::uniform(s.seed, stream, k) * s.deep_count) % s.deep_count]]
                              : starts[depth * phases + phase];
    const physics::V position{(2.f * cudarl::rng::uniform(s.seed, stream, k + 1) - 1.f) * s.start_box * float(pond.water_radius_x_m), 0.f,
                              (2.f * cudarl::rng::uniform(s.seed, stream, k + 2) - 1.f) * s.start_box * float(pond.water_radius_z_m)};
    float aim = 2.f * tail::pi * cudarl::rng::uniform(s.seed, stream, k + 3);
    if (near_start) {
        // Roughly along the bank: the bed normal's horizontal part points
        // into the pond; the tangent is perpendicular to it.
        const auto q = cudarl::pond_geometry_v1::sample(pond, position.x, position.z);
        if (!q.valid) return false;
        const float inward = atan2f(float(q.normal.z), float(q.normal.x));
        const float side = cudarl::rng::uniform(s.seed, stream, k + 4) < .5f ? -1.f : 1.f;
        // 45..105 degrees from the inward normal: along the bank, never
        // steeply toward it (those starts are unrecoverable for any chooser).
        aim = inward + side * (tail::pi * .5f - (cudarl::rng::uniform(s.seed, stream, k + 5) * 60.f - 15.f) * (tail::pi / 180.f));
    }
    const auto incoming = source.legs[source.active_leg].heading;
    const auto target = physics::axis_rotation({0, 1, 0}, aim).rotate({1, 0, 0});
    const float yaw = atan2f(physics::cross(incoming, target).y, physics::dot(incoming, target));
    rc::initialize(w, source, position, yaw, kind, config);
    if (w.fault) return false;
    const double gap = tail::shoreline_clearance_m(pond, w.motor.navigation.motion.body, w.pose);
    if (!(gap >= .004) || (near_start && gap > .030)) return false;
    return !(gap < .100 && wp::approaching(pond, position, target));
}

// One block per lane that needs a start; its 32 threads test consecutive
// candidates at once and the lowest-numbered acceptable one is used, so the
// result does not depend on thread timing.
__global__ void place_lanes(Lane* lanes, const tail::NavigationWorld* starts, tail::steering::Kind kind,
                            tail::steering::Config config, cudarl::pond_geometry_v1::Parameters pond, Settings s,
                            Stats* stats) {
    const int i = blockIdx.x, j = threadIdx.x;
    auto& lane = lanes[i];
    if (!lane.needs_start || lane.warming) return;
    rc::World w;
    for (;;) {
        const int attempt = lane.attempt + j;
        const bool ok = attempt < max_start_attempts && candidate(i, lane.episode, attempt, starts, kind, config, pond, s, w);
        const unsigned found = __ballot_sync(0xffffffffu, ok);
        if (found) {
            const int first = __ffs(found) - 1;
            __syncwarp();
            if (j == first) {
                const uint32_t stream = uint32_t(i) * 65537u + lane.episode * 7919u;
                lane.w = w;
                lane.near_start = cudarl::rng::uniform(s.seed, stream, 0) < s.near_fraction;
                lane.depth = int(cudarl::rng::uniform(s.seed, stream, 1) * depths) % depths;
                lane.attempt += first + 1;
                lane.warming = true;
            }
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

__global__ void observe_lanes(const Lane* lanes, cudarl::pond_geometry_v1::Parameters pond, float* obs) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= worlds) return;
    float out[wp::inputs];
#ifdef CUDARL_WHOLE_POND_STALE
    wp::observe(lanes[i].w, lanes[i].stale, pond, out);
#else
    wp::observe(lanes[i].w, pond, out);
#endif
    for (int k = 0; k < wp::inputs; ++k) obs[i * wp::inputs + k] = out[k];
}

// ---- Batched clearance proofs (same results as the per-substep guard) -------
// Near the bank most substeps need the expensive local proof, and one GPU
// thread per world runs those serially. Instead, each decision is first
// drafted on a private copy of the world whose guard only records the poses
// that need a proof. Those proofs then run one per thread across the GPU.
// The real integration repeats the identical physics and consumes a cached
// proof only when the head and every spine coordinate match bit for bit;
// anything else falls back to the native query. Nothing drafted reaches the
// rollout: no state, reward, observation or stop.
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
        return 1.; // a draft never stops on an undecided bound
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

__device__ unsigned long long profile_queries[2], profile_cycles, profile_slow;

__global__ void draft_lanes(const Lane* lanes, const int* action, const float* gait, const float* motor,
                            cudarl::pond_geometry_v1::Parameters pond, prefetch::Query* queries, int* counts) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= worlds) return;
    counts[i] = 0;
    const auto& source = lanes[i].w;
    const bool warm = lanes[i].warming;
    // Far from any bank the cheap bound decides; skip the draft.
    if (tail::submerged_gap_m(pond, source.motor.navigation.motion.body, source.pose) > .02) return;
    auto copy = source;
    if (!warm && !wp::accept(copy, action[i])) return;
    int n = 0;
    rc::advance(copy, gait, motor, pond, rc::decision_controls, false, prefetch::Record{queries + i * prefetch::capacity, &n});
    counts[i] = n;
    atomicAdd(&profile_queries[warm], (unsigned long long)n);
}

__global__ void certify_queries(prefetch::Query* queries, const int* counts, cudarl::pond_geometry_v1::Parameters pond) {
    const int world = blockIdx.y, j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= counts[world]) return;
    auto& q = queries[world * prefetch::capacity + j];
    physics::BodyState body{}; tail::Snapshot pose{};
    body.position = q.head;
    for (int i = 0; i <= tail::stations; ++i) pose.spine_m[i] = q.spine[i];
    const long long t0 = clock64();
    q.gap = tail::motion_wet_gap_m(pond, body, pose);
    const long long dt = clock64() - t0;
    atomicAdd(&profile_cycles, (unsigned long long)dt);
    if (dt > 1000000) atomicAdd(&profile_slow, 1ull);
}

__global__ void step_lanes(Lane* lanes, const int* action, const float* gait, const float* motor,
                           cudarl::pond_geometry_v1::Parameters pond, Settings s, float* reward, float* done,
                           float* truncated, float* cost, float* final_obs, Stats* stats,
                           const prefetch::Query* queries, const int* counts, float* warmup_row, void* snapshots_raw, Pool pool) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= worlds) return;
    auto& lane = lanes[i];
#ifdef CUDARL_WHOLE_POND_STALE
    LaneSnapshot* snaps = static_cast<LaneSnapshot*>(snapshots_raw) + rewind_slots * i;
#else
    (void)snapshots_raw;
#endif
    auto& st = stats[i];
    reward[i] = 0.f; done[i] = 0.f; truncated[i] = 0.f; warmup_row[i] = 0.f; cost[i] = 0.f;
    if (lane.warming) {
        // A freshly placed lane spends this decision on its 0.8 s warmup. The
        // sampled action has no effect, so the row is excluded from the policy
        // gradient (zero advantage) and earns nothing.
        warmup_row[i] = 1.f;
        int next = 0;
        const auto r = rc::advance(lane.w, gait, motor, pond, rc::decision_controls, false,
            prefetch::Certified{queries + i * prefetch::capacity, counts[i], &next});
        st.warmup_substeps += r.attempted_substeps;
        lane.warming = false;
        if (lane.w.fault || !rc::ready(lane.w)) { done[i] = 1.f; return; } // re-placed next decision
        lane.needs_start = false;
        lane.decisions = 0;
        lane.attempt = 0;
        lane.straight_run = 0;
#ifdef CUDARL_WHOLE_POND_STALE
        wp::stale_reset(lane.stale);
        wp::stale_update(lane.stale, pond, lane.w.pose.com_m, lane.w.motor.navigation.motion.controls);
        lane.rewinds_used = 0; lane.snap_count = 0;
        lane.track_n = 0;
#endif
        if (s.stagger && lane.episode == 0)
            lane.decisions = int(cudarl::rng::uniform(s.seed, uint32_t(i) * 65537u + 0x5a5a5a5au, 3) * s.episode_decisions) % s.episode_decisions;
        ++st.starts;
        st.near_starts += lane.near_start;
        return;
    }
    if (!wp::accept(lane.w, action[i])) {
        lane.w.fault = rc::InvalidUse;
    } else {
        int next = 0;
        const auto visits_before = lane.w.visits;
        const auto r = rc::advance(lane.w, gait, motor, pond, rc::decision_controls, false,
            prefetch::Certified{queries + i * prefetch::capacity, counts[i], &next});
        // Keep a margin: clearance under margin_m (20 mm) at the end of a decision costs up
        // to s.margin_cost. A lower bound, so it never rewards true contact.
        float shaped = r.reward;
        // Optional extra credit for each newly visited 5 cm cell (the chooser senses
        // visitation through its novelty inputs).
        shaped += s.cell_bonus * float(lane.w.visits - visits_before);
#ifdef CUDARL_WHOLE_POND_STALE
        // Entering a patch pays by how long it has gone unvisited (never: full).
        shaped += s.stale_bonus * wp::stale_update(lane.stale, pond, lane.w.pose.com_m, lane.w.motor.navigation.motion.controls);
        { const float q = lane.stale.crossed; shaped += s.cross_bonus * q * q * q * q; } // straight crossings earn most
        // Circling the pond the same way for minutes costs, growing with the lap
        // rate; the chooser senses that rate as an input.
        { const float l = wp::clamp1(lane.stale.laps_per_hour / 20.f); shaped -= s.lap_cost * l * l; }
#endif
#ifdef CUDARL_WHOLE_POND_COMMIT
        // Changing the held course costs a little, more for bigger changes. Both
        // depend only on the action just taken, which the chooser knows.
        {
            const float offset = fabsf(wp::commit_offset_deg(action[i]));
            if (offset > 0.f) shaped -= s.switch_cost + s.size_cost * offset / 90.f;
        }
#endif
        if (!lane.w.fault && s.margin_cost > 0.f) {
            const double clear = tail::shoreline_clearance_m(pond, lane.w.motor.navigation.motion.body, lane.w.pose);
            if (clear < s.margin_m) shaped -= s.margin_cost * float(1. - fmax(clear, 0.) / s.margin_m);
        }
        // Holding a heading: a straight decision earns up to straight_bonus, growing
        // with the length of the current straight run so long runs pay most.
#ifdef CUDARL_WHOLE_POND_COMMIT
        lane.straight_run = wp::commit_offset_deg(action[i]) == 0.f ? lane.straight_run + 1 : 0; // heading held
#else
        lane.straight_run = rc::action_rate_deg_s(action[i]) == 0.f ? lane.straight_run + 1 : 0;
#endif
        if (!lane.w.fault && lane.straight_run > 0)
            shaped += s.straight_bonus * float(min(lane.straight_run, s.straight_ramp)) / float(s.straight_ramp);
        // Swimming an actually straight path: over the last 10 decisions (8 s), chord over
        // path length, to the fourth power so only nearly straight stretches pay much.
        {
            const int slot = lane.track_n % 11;
            lane.track_x[slot] = float(lane.w.pose.com_m.x); lane.track_z[slot] = float(lane.w.pose.com_m.z);
            ++lane.track_n;
            if (!lane.w.fault && s.path_straight_bonus > 0.f && lane.track_n >= 11) {
                // Same measure as the evaluator: course change between consecutive 4 s chords.
                const int p0 = lane.track_n % 11, p5 = (lane.track_n + 5) % 11;
                const float ax = lane.track_x[p5] - lane.track_x[p0], az = lane.track_z[p5] - lane.track_z[p0];
                const float bx = lane.track_x[slot] - lane.track_x[p5], bz = lane.track_z[slot] - lane.track_z[p5];
                if (hypotf(ax, az) > .015f && hypotf(bx, bz) > .015f) {
                    const float turn_deg_s = fabsf(atan2f(ax * bz - az * bx, ax * bx + az * bz)) * 57.29578f / 4.f;
                    const float r = turn_deg_s / 1.5f;
                    // Straight swimming straight at the bank earns less: credit fades from full at
                    // s.straight_room_m of open water ahead (along the current chord) to none at half that.
                    float ahead = 1.f;
                    if (s.straight_room_m > 0.f) {
                        const float n = hypotf(bx, bz), ux = bx / n, uz = bz / n;
                        const float ia = 1.f / float(pond.water_radius_x_m), ib = 1.f / float(pond.water_radius_z_m);
                        const float px = lane.track_x[slot] * ia, pz = lane.track_z[slot] * ib, qx = ux * ia, qz = uz * ib;
                        const float A = qx * qx + qz * qz, B = 2.f * (px * qx + pz * qz), C = px * px + pz * pz - 1.f;
                        const float disc = B * B - 4.f * A * C;
                        const float t = disc > 0.f ? (-B + sqrtf(disc)) / (2.f * A) : 0.f; // metres to the water edge ahead
                        ahead = fminf(1.f, fmaxf(0.f, (t - .5f * s.straight_room_m) / (.5f * s.straight_room_m)));
                    }
                    shaped += s.path_straight_bonus * expf(-r * r) * ahead;
                }
            }
        }
        // A guard stop ends the swim in the app too: it costs extra.
        if (lane.w.fault == rc::Clearance || lane.w.fault == rc::PoseEnvelope || lane.w.fault == rc::CueUnavailable)
            shaped -= s.fault_cost;
        reward[i] = shaped;
        st.substeps += r.attempted_substeps;
        st.reward += shaped;
    }
#ifdef CUDARL_WHOLE_POND_STALE
    // A close call (still swimming, but within rewind_gap_m of the bank) ends this
    // stretch as a time limit (bootstrapped from its value) and retries it from the
    // older snapshot below.
    bool close_call = false;
    if (!lane.w.fault && s.rewind_gap_m > 0.f && lane.rewinds_used < s.rewinds && lane.snap_count >= 3)
        close_call = tail::shoreline_clearance_m(pond, lane.w.motor.navigation.motion.body, lane.w.pose) < s.rewind_gap_m;
#else
    const bool close_call = false;
#endif
    ++lane.decisions;
    if (lane.w.fault) {
        done[i] = 1.f;
        cost[i] = 1.f; st.cost += 1.f;
        if (lane.w.fault == rc::Clearance) ++st.clearance; else ++st.other_faults;
    } else if (close_call || lane.decisions >= s.episode_decisions) {
        done[i] = 1.f; truncated[i] = 1.f; if (!close_call) ++st.time_limits;
        if (close_call) { cost[i] = s.close_cost; st.cost += s.close_cost; }
        float out[wp::inputs];
#ifdef CUDARL_WHOLE_POND_STALE
        wp::observe(lane.w, lane.stale, pond, out);
#else
        wp::observe(lane.w, pond, out);
#endif
        for (int k = 0; k < wp::inputs; ++k) final_obs[i * wp::inputs + k] = out[k];
    }
    if (done[i] != 0.f) {
        ++st.episodes_ended;
        st.visits_at_end += lane.w.visits;
        lane.needs_start = true;
        ++lane.episode;
    }
#ifdef CUDARL_WHOLE_POND_STALE
    if (done[i] != 0.f && (close_call || lane.w.fault == rc::Clearance) && lane.rewinds_used < s.rewinds && lane.snap_count >= 3) {
        // Restart this swim k snapshots back (k = 4..7: 24-56 s; fewer if the swim is young).
        const int avail = min(lane.snap_count, rewind_slots);
        const int lo = min(4, avail), hi = min(7, avail);
        const int k = lo + min(hi - lo, int(cudarl::rng::uniform(s.seed, uint32_t(i) * 65537u + lane.episode * 131u + uint32_t(lane.rewinds_used), 7) * float(hi - lo + 1)));
        const auto& from = snaps[(lane.snap_count - k) % rewind_slots];
        lane.w = from.w; lane.stale = from.stale;
        lane.decisions = from.decisions; lane.straight_run = from.straight_run;
        lane.needs_start = false; ++lane.rewinds_used; ++st.rewinds; lane.track_n = 0;
        lane.snap_count -= k - 1; // the restored snapshot is now the newest
        if (pool.flag) { static_cast<LaneSnapshot*>(pool.harvest)[i] = from; pool.flag[i] = 1; }
    } else if (done[i] != 0.f && s.pool_fraction > 0.f && *pool.count > 0u
               && cudarl::rng::uniform(s.seed, uint32_t(i) * 65537u + lane.episode * 131u, 8) < s.pool_fraction) {
        // Start the next swim from a saved moment before someone's close call.
        const unsigned n = min(*pool.count, unsigned(pool_slots));
        const unsigned j = min(n - 1u, unsigned(cudarl::rng::uniform(s.seed, uint32_t(i) * 65537u + lane.episode * 131u, 9) * float(n)));
        const auto& from = static_cast<const LaneSnapshot*>(pool.entries)[j];
        lane.w = from.w; lane.stale = from.stale;
        lane.decisions = max(0, s.episode_decisions - 150); // a 2-minute practice swim, then back to normal starts
        lane.straight_run = from.straight_run;
        lane.needs_start = false; lane.rewinds_used = 0; lane.snap_count = 0; lane.track_n = 0; ++st.pool_starts;
    } else if (done[i] == 0.f && s.rewinds > 0 && lane.decisions % rewind_every == 0) {
        auto& to = snaps[lane.snap_count % rewind_slots];
        to.w = lane.w; to.stale = lane.stale; to.decisions = lane.decisions; to.straight_run = lane.straight_run; to.valid = true;
        ++lane.snap_count;
    }
#endif
}

__global__ void commit_harvest(Pool pool) {
#ifdef CUDARL_WHOLE_POND_STALE
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= worlds || !pool.flag[i]) return;
    pool.flag[i] = 0;
    const unsigned slot = atomicAdd(pool.count, 1u) % unsigned(pool_slots);
    static_cast<LaneSnapshot*>(pool.entries)[slot] = static_cast<const LaneSnapshot*>(pool.harvest)[i];
#else
    (void)pool;
#endif
}

// Constrained PPO: the policy follows the reward advantage minus lambda times the danger
// advantage, each standardized first, so lambda alone sets how much caution matters.
__global__ void combine_advantages(float* advantages, const float* cost_adv, const float* r_stats, const float* c_stats, float lambda) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows) return;
    const float ar = (advantages[i] - r_stats[0]) / (r_stats[1] + 1e-8f);
    const float ac = (cost_adv[i] - c_stats[0]) / (c_stats[1] + 1e-8f);
    advantages[i] = (ar - lambda * ac) / (1.f + lambda);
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

#ifdef CUDARL_WHOLE_POND_STALE
// Mirror-symmetric chooser: rows [x; mirror(x)], then logits averaged with the
// mirror's logits for the mirrored action, and the gradient split back to both.
__global__ void mirror_pair(const float* in, int n, float* out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * wp::inputs) return;
    const int r = i / wp::inputs, k = i % wp::inputs;
    float sign; const int src = wp::mirror_source(k, sign);
    out[i] = in[i];
    out[size_t(n + r) * wp::inputs + k] = sign * in[size_t(r) * wp::inputs + src];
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
#endif

void check_launch() { CUDA_CHECK_THROW(cudaGetLastError()); }

// Phase timing: elapsed GPU milliseconds between consecutive marks.
struct Timer {
    std::vector<cudaEvent_t> events; std::vector<int> phase; double ms[6]{};
    void mark(int p, cudaStream_t s) {
        cudaEvent_t e; CUDA_CHECK_THROW(cudaEventCreate(&e)); CUDA_CHECK_THROW(cudaEventRecord(e, s));
        events.push_back(e); phase.push_back(p);
    }
    void collect() {
        for (size_t i = 1; i < events.size(); ++i) {
            float t = 0; CUDA_CHECK_THROW(cudaEventElapsedTime(&t, events[i - 1], events[i])); ms[phase[i]] += t;
        }
        for (auto e : events) cudaEventDestroy(e);
        events.clear(); phase.clear();
    }
};

template<class T> std::vector<T> download(const device_ptr<T>& p, size_t n) {
    std::vector<T> h(n);
    CUDA_CHECK_THROW(cudaMemcpy(h.data(), p.get(), n * sizeof(T), cudaMemcpyDeviceToHost));
    return h;
}

void save_state(const fs::path& path, const nn::GpuMlp& actor, const nn::GpuMlp& critic,
                const nn::GpuAdam& actor_adam, const nn::GpuAdam& critic_adam, int update, uint32_t version) {
    cudarl::checkpoint::Writer out;
    out.value<uint32_t>(0x53505057); out.value<uint32_t>(version); out.value(update);
    out.array(actor.get_params()); out.array(critic.get_params());
    actor_adam.save(out); critic_adam.save(out);
    cudarl::checkpoint::write_atomic(path.string(), out.data);
}

// Start from a version-1 (47-input) training state: networks expanded with a
// zero column for the new input, fresh Adam moments.
// Constrained PPO: the danger critic, its Adam state and lambda, saved beside each training state.
constexpr uint32_t danger_magic = 0x43445057, danger_version = 1; // "WPDC"
void save_danger(const fs::path& path, const nn::GpuMlp& critic, const nn::GpuAdam& adam, float lambda) {
    cudarl::checkpoint::Writer out;
    out.value(danger_magic); out.value(danger_version); out.value(lambda);
    out.array(critic.get_params()); adam.save(out);
    cudarl::checkpoint::write_atomic(path.string(), out.data);
}
float load_danger(const fs::path& path, nn::GpuMlp& critic, nn::GpuAdam& adam) {
    auto bytes = cudarl::checkpoint::read(path.string()); cudarl::checkpoint::Reader in{bytes};
    if (in.value<uint32_t>() != danger_magic || in.value<uint32_t>() != danger_version) throw std::runtime_error("--cost-resume: not a version-1 danger critic");
    const float lambda = in.value<float>();
    critic.set_params(in.array<float>(critic.num_params())); adam.load(in); in.finish();
    return lambda;
}

int import_v1(const fs::path& path, nn::GpuMlp& actor, nn::GpuMlp& critic) {
    auto bytes = cudarl::checkpoint::read(path.string()); cudarl::checkpoint::Reader in{bytes};
    if (in.value<uint32_t>() != 0x53505057 || in.value<uint32_t>() != 1) throw std::runtime_error("Whole-pond state mismatch");
    const int update = in.value<int>();
    constexpr int h = wp::hidden, v1 = wp::v1_inputs;
    actor.set_params(wp::expand_v1(in.array<float>((v1 + 1) * h + (h + 1) * h + (h + 1) * wp::actions), wp::actions));
    critic.set_params(wp::expand_v1(in.array<float>((v1 + 1) * h + (h + 1) * h + (h + 1) * 1), 1));
    return update;
}

int load_state(const fs::path& path, nn::GpuMlp& actor, nn::GpuMlp& critic, nn::GpuAdam& actor_adam,
               nn::GpuAdam& critic_adam, uint32_t version) {
    auto bytes = cudarl::checkpoint::read(path.string()); cudarl::checkpoint::Reader in{bytes};
    if (in.value<uint32_t>() != 0x53505057 || in.value<uint32_t>() != version) throw std::runtime_error("Whole-pond state mismatch");
    const int update = in.value<int>();
    actor.set_params(in.array<float>(actor.num_params()));
    critic.set_params(in.array<float>(critic.num_params()));
    actor_adam.load(in); critic_adam.load(in); in.finish();
    return update;
}
} // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 8) throw std::runtime_error(
            "Usage: GAIT MOTOR STARTS72 STARTS75 STARTS80 OUTPUT UPDATES [--resume STATE] [--episode-decisions N] [--near F] [--seed S]");
        const fs::path output = fs::u8path(argv[6]);
        const int updates = std::stoi(argv[7]);
        Settings settings;
        fs::path resume, import;
        fs::path actor_override; // --actor: start from a saved checkpoint actor (critic and Adam from --resume)
        float cost_lambda = 0.f, cost_lambda_lr = .05f, cost_lambda_max = 20.f; fs::path cost_resume; // constrained PPO
        fs::path trunk; // --trunk-from: a version-2 training state whose sensing layers and critic seed a new heading-commit chooser
        fs::path import_v3; // a version-3 (heading-commit) state, expanded with zero columns for the memory senses
        bool import_from_v4a = false; // --import-v4a: a 91-input version-4 state
        for (int a = 8; a + 1 < argc; a += 2) {
            const std::string key = argv[a];
            if (key == "--resume") resume = fs::u8path(argv[a + 1]);
            else if (key == "--import-v1") import = fs::u8path(argv[a + 1]);
            else if (key == "--actor") actor_override = fs::u8path(argv[a + 1]);
            else if (key == "--episode-decisions") settings.episode_decisions = std::stoi(argv[a + 1]);
            else if (key == "--near") settings.near_fraction = std::stof(argv[a + 1]);
            else if (key == "--deep") settings.deep_fraction = std::stof(argv[a + 1]);
            else if (key == "--stale-bonus") settings.stale_bonus = std::stof(argv[a + 1]);
            else if (key == "--import-v3") import_v3 = fs::u8path(argv[a + 1]);
            else if (key == "--import-v4a") { import_v3 = fs::u8path(argv[a + 1]); import_from_v4a = true; }
            else if (key == "--lap-cost") settings.lap_cost = std::stof(argv[a + 1]);
            else if (key == "--mirror") settings.mirror = std::stoi(argv[a + 1]) != 0;
            else if (key == "--cross-bonus") settings.cross_bonus = std::stof(argv[a + 1]);
            else if (key == "--rewinds") settings.rewinds = std::stoi(argv[a + 1]);
            else if (key == "--rewind-gap-mm") settings.rewind_gap_m = std::stof(argv[a + 1]) / 1000.f;
            else if (key == "--pool") settings.pool_fraction = std::stof(argv[a + 1]);
            else if (key == "--path-straight-bonus") settings.path_straight_bonus = std::stof(argv[a + 1]);
            else if (key == "--cost-target-per-h") settings.cost_target_per_h = std::stof(argv[a + 1]);
            else if (key == "--close-cost") settings.close_cost = std::stof(argv[a + 1]);
            else if (key == "--cost-lambda") cost_lambda = std::stof(argv[a + 1]);
            else if (key == "--cost-lambda-lr") cost_lambda_lr = std::stof(argv[a + 1]);
            else if (key == "--cost-lambda-max") cost_lambda_max = std::stof(argv[a + 1]); // caps caution (too much makes it circle the edge)
            else if (key == "--cost-resume") cost_resume = argv[a + 1];
            else if (key == "--straight-room-mm") settings.straight_room_m = std::stof(argv[a + 1]) / 1000.f;
            else if (key == "--cell-bonus") settings.cell_bonus = std::stof(argv[a + 1]);
            else if (key == "--switch-cost") settings.switch_cost = std::stof(argv[a + 1]);
            else if (key == "--size-cost") settings.size_cost = std::stof(argv[a + 1]);
            else if (key == "--stagger") { settings.stagger = std::stoi(argv[a + 1]) != 0; }
            else if (key == "--trunk-from") trunk = fs::u8path(argv[a + 1]);
            else if (key == "--straight-bonus") settings.straight_bonus = std::stof(argv[a + 1]);
            else if (key == "--straight-ramp") settings.straight_ramp = std::max(1, std::stoi(argv[a + 1]));
            else if (key == "--start-box") settings.start_box = std::stof(argv[a + 1]);
            else if (key == "--entropy") settings.entropy = std::stof(argv[a + 1]);
            else if (key == "--actor-lr") settings.actor_lr = std::stof(argv[a + 1]);
            else if (key == "--fault-cost") settings.fault_cost = std::stof(argv[a + 1]);
            else if (key == "--margin-mm") settings.margin_m = std::stof(argv[a + 1]) * .001f;
            else if (key == "--margin-cost") settings.margin_cost = std::stof(argv[a + 1]);
            else if (key == "--seed") settings.seed = uint32_t(std::stoul(argv[a + 1]));
            else throw std::runtime_error("Unknown option " + key);
        }
        if (fs::exists(output / "progress.csv") && resume.empty() && import.empty() && trunk.empty() && import_v3.empty()) throw std::runtime_error("Output exists; pass --resume");
        fs::create_directories(output / "actors"); fs::create_directories(output / "states");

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
        std::cout << "deep rows " << settings.deep_count << " fraction " << settings.deep_fraction << std::endl;

        size_t stack = 0; CUDA_CHECK_THROW(cudaDeviceGetLimit(&stack, cudaLimitStackSize));
        CUDA_CHECK_THROW(cudaDeviceSetLimit(cudaLimitStackSize, std::max(stack, size_t{32768})));
        cudaStream_t stream = nullptr;
        device_ptr<float> d_gait(gait.size()), d_motor(packed.size());
        device_ptr<tail::NavigationWorld> d_starts(starts.size());
        CUDA_CHECK_THROW(cudaMemcpy(d_gait.get(), gait.data(), gait.size() * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK_THROW(cudaMemcpy(d_motor.get(), packed.data(), packed.size() * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK_THROW(cudaMemcpy(d_starts.get(), starts.data(), starts.size() * sizeof(tail::NavigationWorld), cudaMemcpyHostToDevice));

        device_ptr<Lane> lanes(worlds);
        {
            std::vector<Lane> init(worlds);
            CUDA_CHECK_THROW(cudaMemcpy(lanes.get(), init.data(), worlds * sizeof(Lane), cudaMemcpyHostToDevice));
        }
        device_ptr<Stats> stats(worlds);
#ifdef CUDARL_WHOLE_POND_STALE
        device_ptr<LaneSnapshot> snapshots(size_t(rewind_slots) * worlds);
        CUDA_CHECK_THROW(cudaMemset(snapshots.get(), 0, size_t(rewind_slots) * worlds * sizeof(LaneSnapshot)));
        void* snapshots_ptr = snapshots.get();
        device_ptr<LaneSnapshot> pool_entries(pool_slots), pool_harvest(worlds);
        device_ptr<unsigned> pool_count(1); device_ptr<int> pool_flag(worlds);
        CUDA_CHECK_THROW(cudaMemset(pool_count.get(), 0, sizeof(unsigned)));
        CUDA_CHECK_THROW(cudaMemset(pool_flag.get(), 0, worlds * sizeof(int)));
        Pool pool{pool_entries.get(), pool_count.get(), pool_harvest.get(), pool_flag.get()};
        std::cout << "rewind snapshots " << (double(rewind_slots) * worlds * sizeof(LaneSnapshot) / 1048576.) << " MiB" << std::endl;
#else
        void* snapshots_ptr = nullptr;
        Pool pool{};
#endif
        device_ptr<float> obs(size_t(rows) * wp::inputs), final_obs(size_t(worlds) * wp::inputs);
        device_ptr<float> logits(size_t(rows) * wp::actions), logp(rows), values(rows), reward(rows), done(rows),
            truncated(rows), final_values(rows), last_values(worlds), advantages(rows), returns(rows), adv_stats(2);
        const bool constrained = settings.cost_target_per_h > 0.f;
        constexpr float cost_gamma = .98f; // danger horizon about 40 s (0.8 s decisions)
        device_ptr<float> cost(rows), cost_values(rows), final_costs(rows), last_costs(worlds), cost_adv(rows), cost_ret(rows),
            cost_stats(2), mb_cost_ret(batch_size), dcost(batch_size);
        device_ptr<int> act(rows);
        device_ptr<float> warmup_row(rows);
        device_ptr<float> mb_obs(size_t(batch_size) * wp::inputs), mb_logp(batch_size), mb_adv(batch_size),
            mb_ret(batch_size), dlogits(size_t(batch_size) * wp::actions), dvalues(batch_size), row_stats(batch_size * 8),
            ppo_stats(rl::kPpoStats);
        device_ptr<int> mb_act(batch_size);
        device_ptr<prefetch::Query> queries(size_t(worlds) * prefetch::capacity);
        device_ptr<int> query_counts(worlds);
        CUDA_CHECK_THROW(cudaMemset(final_obs.get(), 0, size_t(worlds) * wp::inputs * 4));

        const int max_batch = std::max(worlds, batch_size);
#ifdef CUDARL_WHOLE_POND_STALE
        const uint32_t state_version = settings.mirror ? wp::mirror_version : wp::version;
#else
        if (settings.mirror) throw std::runtime_error("--mirror needs the visit-memory build");
        const uint32_t state_version = wp::version;
#endif
        device_ptr<float> pair_obs(size_t(2) * max_batch * wp::inputs), pair_logits(size_t(2) * max_batch * wp::actions),
            sym_logits(size_t(max_batch) * wp::actions);
        // A mirror-symmetric chooser runs each batch together with its mirror image.
        nn::GpuMlp actor(wp::actor_spec(), 2 * max_batch, settings.seed ^ 0xa11ceu);
        nn::GpuMlp critic(wp::critic_spec(), max_batch, settings.seed ^ 0xc0ffeeu);
        nn::AdamConfig actor_config, critic_config;
        actor_config.lr = settings.actor_lr; actor_config.max_grad_norm = .5f;
        critic_config.lr = 1e-3f; critic_config.max_grad_norm = .5f;
        nn::GpuAdam actor_adam(actor.num_params(), actor_config), critic_adam(critic.num_params(), critic_config);
        nn::GpuMlp cost_critic(wp::critic_spec(), max_batch, settings.seed ^ 0xda1a6e5u);
        nn::GpuAdam cost_adam(cost_critic.num_params(), critic_config);
        int first_update = 0;
        if (!resume.empty()) first_update = load_state(resume, actor, critic, actor_adam, critic_adam, state_version);
        else if (!import.empty()) first_update = import_v1(import, actor, critic);
#ifdef CUDARL_WHOLE_POND_STALE
        else if (!import_v3.empty()) {
            auto bytes = cudarl::checkpoint::read(import_v3.string()); cudarl::checkpoint::Reader in{bytes};
            if (in.value<uint32_t>() != 0x53505057 || in.value<uint32_t>() != (import_from_v4a ? 4u : 3u)) throw std::runtime_error("--import-v3/--import-v4a state version mismatch");
            first_update = in.value<int>();
            const int from = import_from_v4a ? wp::v4a_inputs : wp::v3_inputs;
            const nn::MlpSpec a3{{from, wp::hidden, wp::hidden, wp::actions}, {nn::Activation::Tanh, nn::Activation::Tanh, nn::Activation::Identity}};
            const nn::MlpSpec c3{{from, wp::hidden, wp::hidden, 1}, {nn::Activation::Tanh, nn::Activation::Tanh, nn::Activation::Identity}};
            actor.set_params(wp::expand_inputs(in.array<float>(a3.num_params()), from, wp::actions));
            critic.set_params(wp::expand_inputs(in.array<float>(c3.num_params()), from, 1));
            std::cout << "visit-memory chooser imported from " << import_v3.string() << " (zero columns for the new senses, fresh Adam)" << std::endl;
        }
#endif
#if defined(CUDARL_WHOLE_POND_COMMIT) && !defined(CUDARL_WHOLE_POND_STALE)
        else if (!trunk.empty()) {
            auto bytes = cudarl::checkpoint::read(trunk.string()); cudarl::checkpoint::Reader in{bytes};
            if (in.value<uint32_t>() != 0x53505057 || in.value<uint32_t>() != 2) throw std::runtime_error("--trunk-from needs a version-2 whole-pond state");
            (void)in.value<int>();
            const nn::MlpSpec v2{{wp::inputs, wp::hidden, wp::hidden, rc::actions}, {nn::Activation::Tanh, nn::Activation::Tanh, nn::Activation::Identity}};
            actor.set_params(wp::commit_from_v2(in.array<float>(v2.num_params())));
            critic.set_params(in.array<float>(critic.num_params()));
            std::cout << "heading-commit chooser seeded from " << trunk.string() << std::endl;
        }
#endif
        actor_adam.set_learning_rate(settings.actor_lr); // a resumed run may fine-tune at a new rate
        if (!cost_resume.empty()) {
            cost_lambda = load_danger(cost_resume, cost_critic, cost_adam);
            std::cout << "danger critic resumed, lambda " << cost_lambda << std::endl;
        }
        if (constrained) std::cout << "constrained PPO: target " << settings.cost_target_per_h << " danger/h, close call cost " << settings.close_cost << ", lambda " << cost_lambda << std::endl;
        if (!actor_override.empty()) {
            if (resume.empty()) throw std::runtime_error("--actor needs --resume");
            actor.set_params(wp::read_actor(actor_override.string()));
        }
        // Chooser logits for n observations (mirror-averaged for a version-5 chooser).
#ifdef CUDARL_WHOLE_POND_STALE
        if (settings.mirror) { // the mirror map must be its own inverse
            for (int k = 0; k < wp::inputs; ++k) {
                float s1, s2; const int j = wp::mirror_source(k, s1);
                if (wp::mirror_source(j, s2) != k || s1 != s2) throw std::runtime_error("Mirror map is not an involution");
            }
            for (int a = 0; a < wp::actions; ++a) if (wp::mirror_action(wp::mirror_action(a)) != a) throw std::runtime_error("Mirror action map");
            std::cout << "mirror-symmetric chooser (version 5)" << std::endl;
        }
#endif
        const auto actor_logits = [&](const float* x, int n) -> const float* {
            if (!settings.mirror) { actor.forward(x, n, stream); return actor.output(); }
#ifdef CUDARL_WHOLE_POND_STALE
            mirror_pair<<<(n * wp::inputs + 255) / 256, 256, 0, stream>>>(x, n, pair_obs.get()); check_launch();
            actor.forward(pair_obs.get(), 2 * n, stream);
            symmetrize<<<(n * wp::actions + 255) / 256, 256, 0, stream>>>(actor.output(), n, sym_logits.get()); check_launch();
#endif
            return sym_logits.get();
        };
        const rl::PpoCoefficients coefficients{.20f, settings.entropy, .50f};

        std::ofstream progress(output / "progress.csv", std::ios::app);
        if (first_update == 0)
            progress << "update,wall_s,mean_decision_reward,starts,near_starts,failed_starts,episodes_ended,"
                        "clearance_stops,other_faults,time_limits,mean_cells_at_episode_end,stop_rate_per_hour,"
                        "substeps,policy_loss,value_loss,entropy,approx_kl,clip_fraction\n";
        progress << std::setprecision(6);
        const auto begin = std::chrono::steady_clock::now();
        const int blocks = (worlds + lane_threads - 1) / lane_threads;
        for (int update = first_update; update < first_update + updates; ++update) {
            CUDA_CHECK_THROW(cudaMemset(stats.get(), 0, worlds * sizeof(Stats)));
            Timer timer; timer.mark(0, stream);
            for (int t = 0; t < decisions; ++t) {
                place_lanes<<<worlds, 32, 0, stream>>>(lanes.get(), d_starts.get(), model.kind, config,
                    larger_pond, settings, stats.get()); check_launch();
                timer.mark(0, stream);
                float* o = obs.get() + size_t(t) * worlds * wp::inputs;
                observe_lanes<<<blocks, lane_threads, 0, stream>>>(lanes.get(), larger_pond, o); check_launch();
                timer.mark(1, stream);
                const float* rollout_logits = actor_logits(o, worlds);
                CUDA_CHECK_THROW(cudaMemcpyAsync(logits.get() + size_t(t) * worlds * wp::actions, rollout_logits,
                    size_t(worlds) * wp::actions * 4, cudaMemcpyDeviceToDevice, stream));
                critic.forward(o, worlds, stream);
                copy_values<<<(worlds + 255) / 256, 256, 0, stream>>>(critic.output(), values.get() + t * worlds); check_launch();
                if (constrained) {
                    cost_critic.forward(o, worlds, stream);
                    copy_values<<<(worlds + 255) / 256, 256, 0, stream>>>(cost_critic.output(), cost_values.get() + t * worlds); check_launch();
                }
                rl::sample_actions(logits.get() + size_t(t) * worlds * wp::actions, worlds, wp::actions, settings.seed,
                    uint32_t(update * decisions + t), false, act.get() + t * worlds, logp.get() + t * worlds, stream);
                draft_lanes<<<blocks, lane_threads, 0, stream>>>(lanes.get(), act.get() + t * worlds, d_gait.get(),
                    d_motor.get(), larger_pond, queries.get(), query_counts.get()); check_launch();
                timer.mark(2, stream);
                certify_queries<<<dim3(prefetch::capacity / 32, worlds), 32, 0, stream>>>(queries.get(), query_counts.get(),
                    larger_pond); check_launch();
                timer.mark(3, stream);
                step_lanes<<<blocks, lane_threads, 0, stream>>>(lanes.get(), act.get() + t * worlds, d_gait.get(),
                    d_motor.get(), larger_pond, settings, reward.get() + t * worlds, done.get() + t * worlds,
                    truncated.get() + t * worlds, cost.get() + t * worlds, final_obs.get(), stats.get(), queries.get(), query_counts.get(),
                    warmup_row.get() + t * worlds, snapshots_ptr, pool); check_launch();
                if (pool.flag) { commit_harvest<<<blocks, lane_threads, 0, stream>>>(pool); check_launch(); }
                timer.mark(4, stream);
                critic.forward(final_obs.get(), worlds, stream);
                keep_truncated<<<(worlds + 255) / 256, 256, 0, stream>>>(truncated.get() + t * worlds, critic.output(),
                    final_values.get() + t * worlds); check_launch();
                if (constrained) {
                    cost_critic.forward(final_obs.get(), worlds, stream);
                    keep_truncated<<<(worlds + 255) / 256, 256, 0, stream>>>(truncated.get() + t * worlds, cost_critic.output(),
                        final_costs.get() + t * worlds); check_launch();
                }
            }
            // Bootstrap from the state each lane is in now. Lanes that ended on the
            // last decision have done=1, so their (stale) value is never used.
            observe_lanes<<<blocks, lane_threads, 0, stream>>>(lanes.get(), larger_pond, final_obs.get()); check_launch();
            critic.forward(final_obs.get(), worlds, stream);
            copy_values<<<(worlds + 255) / 256, 256, 0, stream>>>(critic.output(), last_values.get()); check_launch();
            rl::compute_gae(decisions, worlds, reward.get(), values.get(), done.get(), truncated.get(), final_values.get(),
                last_values.get(), gamma, lambda, advantages.get(), returns.get(), stream);
            if (constrained) {
                cost_critic.forward(final_obs.get(), worlds, stream);
                copy_values<<<(worlds + 255) / 256, 256, 0, stream>>>(cost_critic.output(), last_costs.get()); check_launch();
                rl::compute_gae(decisions, worlds, cost.get(), cost_values.get(), done.get(), truncated.get(), final_costs.get(),
                    last_costs.get(), cost_gamma, lambda, cost_adv.get(), cost_ret.get(), stream);
                rl::mean_std(advantages.get(), rows, adv_stats.get(), stream);
                rl::mean_std(cost_adv.get(), rows, cost_stats.get(), stream);
                combine_advantages<<<(rows + 255) / 256, 256, 0, stream>>>(advantages.get(), cost_adv.get(), adv_stats.get(),
                    cost_stats.get(), cost_lambda); check_launch();
            }
            mask_warmups<<<(rows + 255) / 256, 256, 0, stream>>>(warmup_row.get(), advantages.get()); check_launch();
            rl::mean_std(advantages.get(), rows, adv_stats.get(), stream);

            std::array<double, rl::kPpoStats> totals{};
            int minibatches = 0;
            for (int epoch = 0; epoch < epochs; ++epoch) {
                const auto perm = rl::make_permutation(rows, settings.seed ^ uint32_t(update * 131 + epoch));
                for (int first = 0; first < rows; first += batch_size) {
                    rl::gather_minibatch(perm, first, batch_size, wp::inputs, obs.get(), act.get(), logp.get(),
                        advantages.get(), returns.get(), mb_obs.get(), mb_act.get(), mb_logp.get(), mb_adv.get(),
                        mb_ret.get(), stream);
                    const float* mb_logits = actor_logits(mb_obs.get(), batch_size);
                    critic.forward(mb_obs.get(), batch_size, stream);
                    CUDA_CHECK_THROW(cudaMemsetAsync(ppo_stats.get(), 0, rl::kPpoStats * 4, stream));
                    rl::ppo_loss_grad(mb_logits, critic.output(), batch_size, wp::actions, mb_act.get(), mb_logp.get(),
                        mb_adv.get(), mb_ret.get(), adv_stats.get(), coefficients, dlogits.get(), dvalues.get(),
                        row_stats.get(), ppo_stats.get(), stream);
                    actor.zero_grad(stream); critic.zero_grad(stream);
                    if (settings.mirror) {
#ifdef CUDARL_WHOLE_POND_STALE
                        split_grad<<<(batch_size * wp::actions + 255) / 256, 256, 0, stream>>>(dlogits.get(), batch_size, pair_logits.get()); check_launch();
#endif
                        actor.backward(pair_logits.get(), 2 * batch_size, nullptr, stream);
                    } else actor.backward(dlogits.get(), batch_size, nullptr, stream);
                    critic.backward(dvalues.get(), batch_size, nullptr, stream);
                    actor_adam.step(actor.params(), actor.grads(), stream);
                    critic_adam.step(critic.params(), critic.grads(), stream);
                    if (constrained) {
                        gather_rows<<<(batch_size + 255) / 256, 256, 0, stream>>>(perm, first, batch_size, cost_ret.get(), mb_cost_ret.get()); check_launch();
                        cost_critic.forward(mb_obs.get(), batch_size, stream);
                        value_grad<<<(batch_size + 255) / 256, 256, 0, stream>>>(cost_critic.output(), mb_cost_ret.get(), batch_size, dcost.get()); check_launch();
                        cost_critic.zero_grad(stream);
                        cost_critic.backward(dcost.get(), batch_size, nullptr, stream);
                        cost_adam.step(cost_critic.params(), cost_critic.grads(), stream);
                    }
                    const auto s = download(ppo_stats, rl::kPpoStats);
                    for (int k = 0; k < rl::kPpoStats; ++k) totals[k] += s[k] / batch_size;
                    ++minibatches;
                }
            }
            timer.mark(5, stream);
            CUDA_CHECK_THROW(cudaStreamSynchronize(stream));
            timer.collect();
            const auto host = download(stats, worlds);
            Stats sum{};
            for (const auto& s : host) {
                sum.substeps += s.substeps + s.warmup_substeps; sum.starts += s.starts; sum.near_starts += s.near_starts;
                sum.failed_starts += s.failed_starts; sum.clearance += s.clearance; sum.other_faults += s.other_faults;
                sum.time_limits += s.time_limits; sum.visits_at_end += s.visits_at_end; sum.rewinds += s.rewinds; sum.pool_starts += s.pool_starts;
                sum.episodes_ended += s.episodes_ended; sum.reward += s.reward; sum.cost += s.cost;
            }
            const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
            const double hours = double(rows) * .8 / 3600.;
            if (constrained) { // dual ascent: raise lambda while danger runs above target, relax it below
                const double rate = sum.cost / hours;
                cost_lambda = float(std::clamp(cost_lambda + cost_lambda_lr * (rate - settings.cost_target_per_h) / settings.cost_target_per_h, 0., double(cost_lambda_max)));
                std::cout << "danger " << std::setprecision(2) << rate << "/h lambda " << std::setprecision(3) << cost_lambda << "  ";
            }
            progress << update + 1 << ',' << wall << ',' << sum.reward / rows << ',' << sum.starts << ',' << sum.near_starts
                     << ',' << sum.failed_starts << ',' << sum.episodes_ended << ',' << sum.clearance << ','
                     << sum.other_faults << ',' << sum.time_limits << ','
                     << (sum.episodes_ended ? double(sum.visits_at_end) / sum.episodes_ended : 0.) << ','
                     << (sum.clearance + sum.other_faults) / hours << ',' << sum.substeps;
            for (int k = 0; k < rl::kPpoStats; ++k) progress << ',' << totals[k] / minibatches;
            progress << std::endl;
            std::cout << "update " << update + 1 << " wall " << std::fixed << std::setprecision(1) << wall
                      << "s reward/decision " << std::setprecision(4) << sum.reward / rows
                      << " stops/h " << std::setprecision(2) << (sum.clearance + sum.other_faults) / hours << " rewinds " << sum.rewinds << " pool " << sum.pool_starts
                      << " cells/ep " << (sum.episodes_ended ? double(sum.visits_at_end) / sum.episodes_ended : 0.)
                      << " entropy " << totals[2] / minibatches << " | ms start " << int(timer.ms[0]) << " obs "
                      << int(timer.ms[1]) << " draft " << int(timer.ms[2]) << " proofs " << int(timer.ms[3]) << " step "
                      << int(timer.ms[4]) << " ppo " << int(timer.ms[5]) << std::endl;
            {
                unsigned long long q[2], cyc, slow, zero[4]{};
                CUDA_CHECK_THROW(cudaMemcpyFromSymbol(q, profile_queries, sizeof q));
                CUDA_CHECK_THROW(cudaMemcpyFromSymbol(&cyc, profile_cycles, sizeof cyc));
                CUDA_CHECK_THROW(cudaMemcpyFromSymbol(&slow, profile_slow, sizeof slow));
                CUDA_CHECK_THROW(cudaMemcpyToSymbol(profile_queries, zero, 2 * sizeof(unsigned long long)));
                CUDA_CHECK_THROW(cudaMemcpyToSymbol(profile_cycles, zero, sizeof(unsigned long long)));
                CUDA_CHECK_THROW(cudaMemcpyToSymbol(profile_slow, zero, sizeof(unsigned long long)));
                std::cout << "  queries warm " << q[1] << " decision " << q[0] << " mean kcycles "
                          << (q[0] + q[1] ? double(cyc) / (q[0] + q[1]) / 1000. : 0.) << " slow(>1M) " << slow << std::endl;
            }
            if ((update + 1) % 10 == 0 || update + 1 == first_update + updates) {
                char name[64]; std::snprintf(name, sizeof name, "actor-%04d.bin", update + 1);
                wp::write_actor((output / "actors" / name).string(), actor.get_params(), settings.mirror);
                save_state(output / "state.bin", actor, critic, actor_adam, critic_adam, update + 1, state_version);
                char state_name[64]; std::snprintf(state_name, sizeof state_name, "state-%04d.bin", update + 1);
                fs::copy_file(output / "state.bin", output / "states" / state_name, fs::copy_options::overwrite_existing);
                if (constrained) {
                    char danger_name[64]; std::snprintf(danger_name, sizeof danger_name, "danger-%04d.bin", update + 1);
                    save_danger(output / "states" / danger_name, cost_critic, cost_adam, cost_lambda);
                }
            }
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 2;
    }
}

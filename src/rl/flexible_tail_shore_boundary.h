#pragma once

#include "rl/flexible_tail_bank_observation.h"
#include "rl/flexible_tail_curved_bank.h"

namespace cudarl::flexible_tail::shore_boundary {

inline constexpr float horizon_s = 12.f;
inline constexpr float max_cost_per_second = .10f;
static_assert(int(horizon_s / curved_bank::interval_s) * curved_bank::interval_s == horizon_s);

enum class Estimate { NoCourse, Straight, Curved };
struct Risk {
    Estimate estimate = Estimate::NoCourse;
    float seconds_to_loss = horizon_s;

    CUDARL_HD float cost_per_second() const {
        return max_cost_per_second * physics::clamp(1.f - seconds_to_loss / horizon_s, 0.f, 1.f);
    }
};

// Both velocities are actual horizontal COM travel averaged over a tail beat.
// The later sample can be valid before the older one is available at a new start.
CUDARL_HD inline Risk estimate(const physics::BodyState& body, const Snapshot& pose,
    const pond_geometry_v1::Parameters& pond, const BeatCourseSample& now, const BeatCourseSample& previous) {
    if (!now.reliable) return {};
    auto velocity = now.velocity_m_s;
    velocity.y = 0;
    const float speed = physics::norm(velocity);
    if (!(speed >= .003f) || !physics::finite_number(speed)) return {};
    if (previous.reliable) {
        const float rate = yaw_offset_error(previous.velocity_m_s, velocity) / .5f;
        const auto path = curved_bank::project(body, pose, pond, velocity, rate, horizon_s);
        if (path.valid) return {Estimate::Curved, path.loss_s};
    }
    const auto range = bank::transport_range(body, pose, pond, velocity / speed);
    return {Estimate::Straight, range.bounded ? range.distance_m / speed : horizon_s};
}

CUDARL_HD inline Risk observe(const fast::World& world, const pond_geometry_v1::Parameters& pond) {
    return estimate(world.navigation.motion.body, world.pose, pond,
        fast::feedback_sample(world), fast::feedback_sample(world, 25));
}
} // namespace cudarl::flexible_tail::shore_boundary

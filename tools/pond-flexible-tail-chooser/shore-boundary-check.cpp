#include "habitat_config.h"
#include "rl/flexible_tail_shore_boundary.h"

#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>

namespace tail = cudarl::flexible_tail;
namespace physics = cudarl::physics;
namespace shore = tail::shore_boundary;

int main() try {
    const physics::V tangent{0, 0, -.012f};
    tail::BeatCourseSample now{};
    now.velocity_m_s = tangent;
    now.reliable = true;
    auto old_sample = [&](float radians_per_second) {
        auto old = now;
        old.velocity_m_s = physics::axis_rotation({0, 1, 0}, -.5f * radians_per_second).rotate(tangent);
        return old;
    };
    std::cout << std::setprecision(8)
              << "x_m,gap_mm,old_cost_per_s,safe_curve_cost_per_s,outward_curve_cost_per_s\n";
    bool safe_curve_only = false, outward_curve_only = false;
    // Same depth, envelope, velocity and local tangent in every matched row.
    // Only the preceding COM course changes. No movement is integrated.
    for (int x_mm = 500; x_mm <= 660; ++x_mm) {
        physics::BodyState body{};
        body.position = physics::V{.001f*x_mm, -.080f, 0}/physics::scale;
        body.orientation = physics::axis_rotation({0, 1, 0}, tail::pi/2);
        const auto pose = tail::snapshot(body);
        const float gap = float(tail::submerged_gap_m(larger_pond, body, pose));
        if (gap <= 0 || gap > .030f) continue;
        const auto fallback = shore::estimate(body, pose, larger_pond, now, {});
        const auto safe = shore::estimate(body, pose, larger_pond, now, old_sample(.10f));
        const auto unsafe = shore::estimate(body, pose, larger_pond, now, old_sample(-.10f));
        float legacy[tail::bank::inputs];
        tail::bank::observe(body, pose, larger_pond, tangent, true, legacy);
        const float old_cost = legacy[tail::bank::TransportTimeValid] > 0
            ? .10f * physics::clamp(1.f - legacy[tail::bank::ConstantTransportTime]*tail::bank::time_scale_s/12.f, 0.f, 1.f)
            : 0.f;
        if (fallback.estimate != shore::Estimate::Straight || std::abs(fallback.cost_per_second()-old_cost)>1e-7f
            || safe.estimate != shore::Estimate::Curved || unsafe.estimate != shore::Estimate::Curved
            || shore::estimate(body, pose, larger_pond, {}, {}).cost_per_second() != 0)
            throw std::runtime_error("Invalid course or fallback behavior");
        const bool rescued = gap <= .020f && old_cost > .002f && safe.cost_per_second() == 0;
        const bool discovered = old_cost == 0 && unsafe.cost_per_second() > .002f;
        if ((rescued && !safe_curve_only) || (discovered && !outward_curve_only))
            std::cout << body.position.x*physics::scale << ',' << 1000.f*gap << ',' << old_cost << ','
                      << safe.cost_per_second() << ',' << unsafe.cost_per_second() << '\n';
        safe_curve_only |= rescued;
        outward_curve_only |= discovered;
    }
    if (!safe_curve_only || !outward_curve_only
        || shore::Risk{shore::Estimate::Curved,0}.cost_per_second() != .10f
        || shore::Risk{shore::Estimate::Curved,12}.cost_per_second() != 0)
        throw std::runtime_error("Missing matched path-risk distinction or invalid bounds");
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}

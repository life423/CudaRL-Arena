#pragma once

// Opt-in, training-only practice for the heading-commit chooser: the requested
// course rate is always zero and the requested heading jumps by a held offset
// (-90, -45, -20, 0, +20, +45, +90 degrees) at chooser-aligned times. A lane
// pair shares every draw and the odd lane mirrors each offset, so left and
// right turns get exactly the same practice. The sampler only sets requests;
// it applies no action, torque or force and never moves the body.
namespace heading_steps {
CUDARL_HD inline uint32_t draw(int index, uint32_t episode, uint32_t feature) {
    const auto group = cudarl::rng::hash_u32(uint32_t(index / 2) ^ cudarl::rng::hash_u32(episode));
    return cudarl::rng::bits(seed, group, feature);
}
CUDARL_HD inline float side(int index) { return (index & 1) ? -1.f : 1.f; }
#ifdef CUDARL_HEADING_STEPS_WIDE
// Wide practice (v2): also turning round, 135 and 180 degrees, which the chooser
// requests at the bank by stacking offsets.
CUDARL_HD inline float offset_deg(uint32_t bits) {
    constexpr float offsets[12]{-180.f, -135.f, -90.f, -45.f, -20.f, 0.f, 0.f, 20.f, 45.f, 90.f, 135.f, 180.f};
    return offsets[bits % 12u];
}
#else
CUDARL_HD inline float offset_deg(uint32_t bits) {
    constexpr float offsets[8]{-90.f, -45.f, -20.f, 0.f, 0.f, 20.f, 45.f, 90.f};
    return offsets[bits % 8u];
}
#endif
// Hold each request for 0.8, 1.6, 3.2 or 6.4 s (whole chooser decisions).
CUDARL_HD inline int slot_controls(int index, uint32_t episode) {
    return 40 << (draw(index, episode, 12) % 4u);
}
CUDARL_HD inline tail::steering::Config request(int index, uint32_t episode, int controls,
                                              tail::steering::Config cfg) {
#ifdef CUDARL_HEADING_STEPS_SLOW
    // Slow practice (v3): also 3 and 5 mm/s, so turning while slowed or braking is learned.
    constexpr float speeds[]{.003f, .005f, .008f, .012f};
    constexpr unsigned speed_count = 4u;
#else
    constexpr float speeds[]{.008f, .012f};
    constexpr unsigned speed_count = 2u;
#endif
    const auto slot = unsigned(controls / slot_controls(index, episode));
    cfg.target_speed_m_s = speeds[draw(index, episode, 20 + 2 * slot) % speed_count];
    cfg.desired_course_rate_rad_s = 0.f;
    return cfg;
}
CUDARL_HD inline void turn_request(tail::NavigationWorld& nav, float degrees) {
    if (degrees == 0.f) return;
    const auto turn = cudarl::physics::axis_rotation({0, 1, 0}, degrees * tail::pi / 180.f);
    for (int leg = 0; leg < nav.leg_count; ++leg) {
        auto h = turn.rotate(nav.legs[leg].heading);
        h.y = 0.f;
        nav.legs[leg].heading = h / cudarl::physics::norm(h);
    }
    tail::prepare_navigation(nav);
}
// Called after each motor decision: at a slot boundary, move the held heading.
CUDARL_HD inline void maybe_step(Lane& lane, int index, uint32_t episode) {
    auto& nav = lane.state.navigation;
    const int controls = nav.motion.controls;
    const int slot = slot_controls(index, episode);
    if (controls <= 0 || controls % slot) return;
    turn_request(nav, side(index) * offset_deg(draw(index, episode, 21 + 2 * unsigned(controls / slot))));
}
CUDARL_HD inline void begin(Lane& lane, int index) {
    auto& w = lane.state;
    auto& nav = w.navigation;
    auto& motion = nav.motion;
    // One held leg starting along the measured incoming course, then the
    // first offset of this episode (zero for some episodes).
    lane.angle_rad = w.requested_angle_rad = motion.turn_radians = 0.f;
    nav.leg_count = 1;
    nav.legs[0].end_control = motion.turn_controls = w.horizon_controls;
    nav.legs[0].heading = motion.entry_course;
    tail::prepare_navigation(nav);
    const float first = side(index) * offset_deg(draw(index, lane.episode, 21));
    turn_request(nav, first);
    lane.angle_rad = w.requested_angle_rad = motion.turn_radians = first * tail::pi / 180.f;
    const auto cfg = request(index, lane.episode, 0, tail::steering::Config{});
    motion.request.terminal_velocity_m_s = motion.request.heading * cfg.target_speed_m_s;
    fast::update_motion_metrics(w);
}
} // namespace heading_steps

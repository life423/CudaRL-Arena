#pragma once

// Opt-in, training-only command distribution, inside the trainer namespace.
// A pair draws the same starting physics, speeds and hold times. Its requests
// mirror one another. No runtime action or torque is supplied by this sampler.
namespace diverse {
CUDARL_HD inline uint32_t draw(int index, uint32_t episode, uint32_t feature) {
    const auto group = cudarl::rng::hash_u32(uint32_t(index / 2) ^
        cudarl::rng::hash_u32(episode));
    return cudarl::rng::bits(seed, group, feature);
}
CUDARL_HD inline unsigned family(int index, uint32_t episode) {
    return (unsigned(index / 2) + 3u * episode) % 8u;
}
CUDARL_HD inline tail::steering::Config request(int index, uint32_t episode, int controls,
                                              tail::steering::Config cfg) {
    const auto group = family(index, episode);
    const float side = (index & 1) ? -1.f : 1.f;
    constexpr float speeds[]{.006f,.008f,.012f};
    constexpr float rates[]{-8.f,-4.f,-2.f,0.f,2.f,4.f,8.f};
    if (group < 2) { // Straight launches and held modest heading changes.
        cfg.target_speed_m_s = .008f;
        cfg.desired_course_rate_rad_s = 0.f;
    } else if (group < 4) { // Preserve uninterrupted rate practice.
        cfg.target_speed_m_s = speeds[draw(index,episode,10)%3];
        cfg.desired_course_rate_rad_s = side * rates[4+draw(index,episode,11)%3] * tail::pi / 180.f;
    } else {
        // Decisions align with the chooser's 0.8 s clock. Allow 1, 2 or 4
        // intervals per draw. A repeated draw can hold a request longer.
        const int duration = 40 << (draw(index,episode,12)%3);
        const auto slot = unsigned(controls/duration);
        cfg.target_speed_m_s = speeds[draw(index,episode,20+2*slot)%3];
        cfg.desired_course_rate_rad_s = side * rates[draw(index,episode,21+2*slot)%7] * tail::pi / 180.f;
    }
    return cfg;
}
CUDARL_HD inline void begin(Lane& lane,int index) {
    auto& w = lane.state;
    auto& nav = w.navigation;
    auto& motion = nav.motion;
    const unsigned familyId = family(index,lane.episode);
    const float side = (index & 1) ? -1.f : 1.f;
    // The starter validates a conventional turn fixture. Set the initial
    // request relative to the actual incoming course only after validation.
    float degrees = 0.f;
    const float frac = float(draw(index,lane.episode,6)%10001u)*.0001f;
    if (familyId == 0) {
        // Fresh training episodes only. Same rest construction as the launch
        // fixture, using only the training archive's poses and positions.
        const auto p = motion.body.position;
        const auto facing = motion.entry_course;
        const bool bent = draw(index,lane.episode,7)%3u != 0;
        const float yaw = bent ? side*(.5f+2.f*frac)*tail::pi/180.f : 0.f;
        motion.body = cudarl::physics::BodyState{};
        motion.body.position = p;
        motion.body.orientation = cudarl::physics::axis_rotation({0,1,0},atan2f(-facing.z,facing.x)+yaw);
        motion.body.angle[0] = bent ? side*(.01f+.05f*frac) : 0.f;
        motion.body.angle[2] = -.4f*motion.body.angle[0];
        w.pose = tail::snapshot(motion.body);
        motion.history_next = 0;
        for(auto& point:motion.history) point=w.pose.com_m;
        for(int j=0;j<tail::motor_outputs;j++) w.targets[j]=motion.last_targets[j]=0.f;
        nav.legs[0].goal_m = w.pose.com_m;
        fast::set_feedback_mode(w,w.feedback_mode);
    } else if (familyId == 1) {
        degrees = side*(10.f+25.f*frac);
    } else if (familyId == 5) {
        degrees = side*(35.f+50.f*frac);
    } else if (familyId >= 6) {
        degrees = side*(85.f+94.f*frac);
    }
    lane.angle_rad = w.requested_angle_rad = motion.turn_radians = degrees * tail::pi/180.f;
    // One continuous rate leg, as in the live chooser. The inherited two-leg
    // episodes retain their exact old requests through the first boundary.
    nav.leg_count = 1;
    nav.legs[0].end_control = motion.turn_controls = w.horizon_controls;
    nav.legs[0].heading = cudarl::physics::axis_rotation({0,1,0},lane.angle_rad).rotate(motion.entry_course);
    if (familyId == 0) nav.legs[0].choice = tail::Choice::Swim;
    tail::prepare_navigation(nav);
    const auto cfg = request(index,lane.episode,0,tail::steering::Config{});
    motion.request.terminal_velocity_m_s = motion.request.heading * cfg.target_speed_m_s;
    fast::update_motion_metrics(w);
}
} // namespace diverse

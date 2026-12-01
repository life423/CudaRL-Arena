#pragma once

#include "rl/flexible_tail_fast_steering.h"

namespace cudarl::flexible_tail::maneuver_room {

inline constexpr uint64_t identity = 0x4d52323430303103ULL;
inline constexpr int feature_count = 15;
inline constexpr int horizon_seconds = 24;

struct Forecast {
    float minimum_gap_m[feature_count]{};
    float optimistic_gap_m[feature_count]{};
    bool valid = false;
};

// Fitted once from frozen motor 88, start8/heading0/h24. The signed terminal
// course rate and COM speed describe measured travel, not commanded rotation.
// Last column is the in-sample RMS displacement residual, not a safety bound.
struct Response {
    float rate_deg_s, rate_tau_s, speed_mm_s, speed_tau_s, fit_error_mm;
};
struct Release {float gain, course_tau_s, speed_tau_s, speed_mm_s, fit_error_mm;};
CUDARL_HD inline Release release(int speed) {
    constexpr Release model[3]{{.996f,.992f,5.227f,9.108f,4.756f},{.987f,.916f,5.038f,9.929f,4.984f},
                               {.990f,1.120f,3.575f,11.826f,5.176f}};
    return model[speed];
}
CUDARL_HD inline Response response(int action) {
    constexpr Response fitted[feature_count]{
        {-5.6320f,.7784f,13.1773f,5.3112f,3.300f}, {-4.0000f,.7952f,10.2223f,12.0880f,.679f},
        {.2670f,.3000f,8.8483f,6.1872f,1.466f}, {4.4480f,.3056f,10.2533f,2.0520f,2.737f},
        {7.3710f,.3032f,19.5133f,6.3944f,5.983f}, {-5.6340f,.9840f,13.3858f,6.2168f,3.352f},
        {-4.0930f,.4800f,10.1768f,.4008f,2.509f}, {.1520f,.3040f,10.2168f,1.2512f,1.063f},
        {4.3700f,.3040f,10.7628f,8.9496f,2.470f}, {7.3570f,.3056f,20.0178f,7.6544f,5.767f},
        {-5.5570f,.4632f,13.8844f,2.7744f,1.553f}, {-4.0880f,.3016f,12.5954f,6.0744f,.809f},
        {.0160f,2.0000f,11.6654f,6.1808f,.685f}, {4.2400f,.3040f,12.0344f,1.9864f,1.654f},
        {7.0970f,.3032f,19.0304f,4.6216f,3.211f}
    };
    return fitted[action];
}

struct Envelope {
    physics::V offset[stations + 2];
    float low_y, high_y, inv_x, inv_z, inv_small_axis, flat_radius, bed_y;
};
CUDARL_HD inline Envelope envelope(const fast::World& world, const pond_geometry_v1::Parameters& pond) {
    Envelope e{};
    e.inv_x = float(1./pond.water_radius_x_m);
    e.inv_z = float(1./pond.water_radius_z_m);
    e.inv_small_axis = fmaxf(e.inv_x, e.inv_z);
    e.flat_radius = float(fmin(pond.flat_radius_x_m/pond.water_radius_x_m,
                               pond.flat_radius_z_m/pond.water_radius_z_m));
    e.bed_y = float(pond.floor_y_m);
    e.low_y = FLT_MAX;
    e.high_y = -FLT_MAX;
    for (int i = 0; i < stations+2; ++i) {
        const auto center = i == 0 ? world.navigation.motion.body.position*physics::scale : world.pose.spine_m[i-1];
        const float radius = i == 0 ? .011f : .012f;
        e.offset[i] = center-world.pose.com_m;
        e.low_y = fminf(e.low_y, center.y-radius);
        e.high_y = fmaxf(e.high_y, center.y+radius);
    }
    return e;
}

CUDARL_HD inline float far_radius(const Envelope& e, physics::V com, float c, float s) {
    float tail_r2 = 0.f, head_r2 = 0.f;
    for (int i = 0; i < stations+2; ++i) {
        const auto p = e.offset[i];
        const float x = (com.x+c*p.x+s*p.z)*e.inv_x;
        const float z = (com.z-s*p.x+c*p.z)*e.inv_z;
        const float r2 = x*x+z*z;
        if (i == 0) head_r2 = r2;
        else tail_r2 = fmaxf(tail_r2, r2);
    }
    return fmaxf(sqrtf(head_r2)+.011f*e.inv_small_axis,
                 sqrtf(tail_r2)+.012f*e.inv_small_axis);
}

// The physical runtime certifies the irregular shoreline using the global
// lower bound on its three harmonics. Use exactly that envelope and smooth
// bed here. Local surface orientation already enters the inherited observer.
CUDARL_HD inline float clearance(const Envelope& e, float radial) {
    constexpr float rim = 1.f-.022f-.014f-.009f;
    const float t = physics::clamp((radial-e.flat_radius)/(rim-e.flat_radius), 0.f, 1.f);
    const float rise = t*t*t*(t*(t*6.f-15.f)+10.f);
    return fminf(e.low_y-e.bed_y*(1.f-rise), -e.high_y)-1.e-6f;
}

CUDARL_HD inline Forecast forecast(const fast::World& world, const pond_geometry_v1::Parameters& pond) {
    Forecast out;
    if (world.beat_feedback.count<2 || world.fault!=fast::Healthy) return out;
    const auto now = fast::feedback_sample(world);
    if (!now.reliable || !pond_geometry_v1::valid_parameters(pond)) return out;
    const auto velocity = now.velocity_m_s;
    const float speed = hypotf(velocity.x, velocity.z);
    if (!(speed >= .003f) || !physics::finite_vector(velocity)) return out;
    const auto previous = fast::feedback_sample(world,25);
    const float initial_rate = previous.reliable ? yaw_offset_error(previous.velocity_m_s,velocity)/.5f : 0.f;
    const float held_error = yaw_offset_error(velocity,world.navigation.motion.request.heading);
    const auto dir = velocity/speed;
    const auto e = envelope(world,pond);
    const float present = far_radius(e,world.pose.com_m,1.f,0.f);
    for (int a=0; a<feature_count; ++a) {
        const auto r = response(a);
        const auto stop_turn = release(a/5);
        const bool holds_heading = a%5==2;
        const float final_rate = r.rate_deg_s*pi/180.f;
        const float final_speed = (holds_heading?stop_turn.speed_mm_s:r.speed_mm_s)*.001f;
        const float tau = holds_heading?stop_turn.course_tau_s:r.rate_tau_s;
        const float decay_rate = expf(-1.f/tau);
        const float decay_speed = expf(-1.f/(holds_heading?stop_turn.speed_tau_s:r.speed_tau_s));
        // Zero rate freezes the *existing request*. It may differ from the
        // current course. The release converges to this measured setpoint
        // with both initial course and initial angular velocity continuous.
        const auto course_at = [&](float t,float decay) {
            if(holds_heading) {
                const float target=stop_turn.gain*held_error;
                return target*(1.f-decay)+(initial_rate-target/tau)*t*decay;
            }
            return final_rate*t+(initial_rate-final_rate)*tau*(1.f-decay);
        };
        float exp_rate_mid = sqrtf(decay_rate), exp_speed_mid = sqrtf(decay_speed);
        float exp_rate_end = decay_rate;
        float far = present;
        auto com = world.pose.com_m;
        for (int j=0;j<horizon_seconds;++j) {
            const float mid = float(j)+.5f;
            const float angle = course_at(mid,exp_rate_mid);
            const float v = final_speed+(speed-final_speed)*exp_speed_mid;
            const float c = cosf(angle), s = sinf(angle);
            com.x += v*(dir.x*c+dir.z*s);
            com.z += v*(dir.z*c-dir.x*s);
            const float end_angle = course_at(float(j+1),exp_rate_end);
            far = fmaxf(far,far_radius(e,com,cosf(end_angle),sinf(end_angle)));
            exp_rate_mid *= decay_rate;
            exp_rate_end *= decay_rate;
            exp_speed_mid *= decay_speed;
        }
        // Inflate horizontal reach by measured calibration uncertainty. This
        // is an estimate only; native 1.25 ms physical clearance stays authoritative.
        out.minimum_gap_m[a] = clearance(e,far+r.fit_error_mm*.001f*e.inv_small_axis);
        const float error_mm=holds_heading?stop_turn.fit_error_mm:r.fit_error_mm;
        // The quintic bed is monotonic analytically. Near its flat endpoint,
        // single-precision evaluation can reverse equal gaps by a few ulps.
        out.optimistic_gap_m[a] = fmaxf(out.minimum_gap_m[a],clearance(e,far-error_mm*.001f*e.inv_small_axis));
    }
    out.valid = true;
    return out;
}

CUDARL_HD inline void encode(const Forecast& f, float* out) {
    for (int i=0;i<feature_count;++i)
        out[i] = f.valid ? physics::clamp(f.minimum_gap_m[i]/.08f,-1.f,1.f) : 0.f;
}

CUDARL_HD inline float recovery_cost(const Forecast& before, const Forecast& after, int action) {
    if (!before.valid || !after.valid || action<0 || action>=feature_count ||
        after.optimistic_gap_m[action]>0.f) return 0.f;
    int lost=0, gained=0;
    for (int i=0;i<feature_count;++i) {
        lost += before.minimum_gap_m[i]>0.f && after.optimistic_gap_m[i]<=0.f;
        gained += before.optimistic_gap_m[i]<=0.f && after.minimum_gap_m[i]>0.f;
    }
    // Charge when the selected continuation is unsafe even with its measured
    // error allowance, and fewer alternative paths still have plausible room.
    // RMS is an uncertainty estimate, never a certified collision bound.
    return .08f*fmaxf(0.f,float(lost-gained))/feature_count;
}
} // namespace cudarl::flexible_tail::maneuver_room


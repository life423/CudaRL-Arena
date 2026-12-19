#pragma once

#include <optional>
#include <string_view>
#include <vector>

namespace pond_repeated_turn {
struct Turn {
    int start_tick, end_tick;
    double from_course_deg, turn_deg;
};

struct Sample {
    int tick, body_generation;
    double requested_course_deg;
    double com_x_m, com_z_m, com_vx_m_s, com_vz_m_s;
    double depth_m, tilt_deg, min_clearance_m;
    bool clearance_certified, physics_ok;
};

struct TurnResult {
    Turn request;
    double target_course_deg;
    std::string_view status;
    std::optional<double> response_s, settle_s, radius_m;
    std::optional<double> final_projected_speed_m_s, final_course_error_deg;
    std::optional<double> min_depth_m, max_depth_m, max_depth_error_m, max_tilt_deg, min_clearance_m;
};

struct Score {
    std::vector<TurnResult> turns;
    int passed_turns = 0;
    bool passed = false;
};

Score score(const std::vector<Turn>& schedule, const std::vector<Sample>& trace);
}

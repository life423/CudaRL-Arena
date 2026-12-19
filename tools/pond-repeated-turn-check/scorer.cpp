#include "scorer.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

namespace pond_repeated_turn {
namespace {
constexpr double tick_s = .05;
constexpr int window_ticks = 20;
constexpr double pi = 3.14159265358979323846;
constexpr double minimum_speed_m_s = .006;
constexpr double course_speed_floor_m_s = .001;
constexpr double response_deg = 10;
constexpr double course_limit_deg = 5;
constexpr double depth_limit_m = .001;
constexpr double tilt_limit_deg = 10;
constexpr double request_tolerance_deg = .001;
constexpr double roundoff = 1e-12;

double wrap(double angle) { return std::remainder(angle, 360.0); }
double course(double vx, double vz) { return std::atan2(-vz, vx) * 180 / pi; }
double projection(double vx, double vz, double heading) {
    const double radians = heading * pi / 180;
    return vx * std::cos(radians) - vz * std::sin(radians);
}
double target(const Turn& turn) { return wrap(wrap(turn.from_course_deg) + turn.turn_deg); }

void validate(const std::vector<Turn>& schedule, const std::vector<Sample>& trace) {
    if (schedule.size() < 4) throw std::invalid_argument("Schedule must contain at least four turns");
    std::array<bool, 4> directions{};
    for (std::size_t i = 0; i < schedule.size(); ++i) {
        const auto& turn = schedule[i];
        const double magnitude = std::abs(turn.turn_deg);
        if (turn.start_tick < window_ticks || turn.end_tick < turn.start_tick ||
            turn.end_tick - turn.start_tick < window_ticks || !std::isfinite(turn.from_course_deg) ||
            (magnitude != 60 && magnitude != 90))
            throw std::invalid_argument("Invalid turn angle, course or window");
        directions[(magnitude == 90 ? 2 : 0) + (turn.turn_deg > 0 ? 1 : 0)] = true;
        if (i == 0) continue;
        const auto& prior = schedule[i - 1];
        if (turn.start_tick != prior.end_tick || (turn.turn_deg > 0) == (prior.turn_deg > 0) ||
            std::abs(wrap(wrap(turn.from_course_deg) - target(prior))) > request_tolerance_deg)
            throw std::invalid_argument("Turns must be contiguous, start from the previous request and alternate direction");
    }
    if (std::find(directions.begin(), directions.end(), false) != directions.end())
        throw std::invalid_argument("Schedule must request both directions of both turn angles");
    if (trace.size() > static_cast<std::size_t>(schedule.back().end_tick) + 1)
        throw std::invalid_argument("Trace extends beyond the scheduled end");
    for (std::size_t i = 0; i < trace.size(); ++i) {
        const auto& sample = trace[i];
        if (sample.tick != static_cast<int>(i) || sample.body_generation < 0)
            throw std::invalid_argument("Trace ticks must be contiguous from zero and body generations nonnegative");
        for (const double value : {sample.requested_course_deg, sample.com_x_m, sample.com_z_m,
                                   sample.com_vx_m_s, sample.com_vz_m_s, sample.depth_m,
                                   sample.tilt_deg, sample.min_clearance_m}) {
            if (!std::isfinite(value)) throw std::invalid_argument("Nonfinite trace value");
        }
        if (sample.tilt_deg < 0 || sample.tilt_deg > 180)
            throw std::invalid_argument("Tilt must be between zero and 180 degrees");
    }
}

std::string_view stop_reason(const Sample& sample, int initial_generation, double requested_course) {
    if (sample.body_generation != initial_generation) return "body_reset";
    if (!sample.physics_ok || sample.depth_m <= 0) return "physics_stop";
    if (!sample.clearance_certified) return "uncertified_clearance";
    if (sample.min_clearance_m <= 0) return "insufficient_clearance";
    if (std::abs(wrap(wrap(sample.requested_course_deg) - requested_course)) > request_tolerance_deg)
        return "request_mismatch";
    return {};
}

struct Velocity {
    double x = 0, z = 0;
};

Velocity last_second(const std::vector<Sample>& trace, std::size_t end) {
    Velocity mean;
    for (auto tick = end + 1 - window_ticks; tick <= end; ++tick) {
        mean.x += trace[tick].com_vx_m_s / window_ticks;
        mean.z += trace[tick].com_vz_m_s / window_ticks;
    }
    return mean;
}

void record_posture(TurnResult& result, const Sample& sample, double reference_depth_m) {
    result.min_depth_m = std::min(result.min_depth_m.value_or(sample.depth_m), sample.depth_m);
    result.max_depth_m = std::max(result.max_depth_m.value_or(sample.depth_m), sample.depth_m);
    const double depth_error = std::abs(sample.depth_m - reference_depth_m);
    result.max_depth_error_m = std::max(result.max_depth_error_m.value_or(0), depth_error);
    result.max_tilt_deg = std::max(result.max_tilt_deg.value_or(0), sample.tilt_deg);
    if (sample.clearance_certified)
        result.min_clearance_m = std::min(result.min_clearance_m.value_or(sample.min_clearance_m),
                                          sample.min_clearance_m);
}

std::optional<double> radius(const std::vector<Sample>& trace, std::size_t from, std::size_t to) {
    if (from >= to) return {};
    double arc_m = 0;
    double rotation_deg = 0;
    for (auto tick = from + 1; tick <= to; ++tick) {
        const auto& a = trace[tick - 1];
        const auto& b = trace[tick];
        if (std::hypot(b.com_vx_m_s, b.com_vz_m_s) < course_speed_floor_m_s) return {};
        arc_m += std::hypot(b.com_x_m - a.com_x_m, b.com_z_m - a.com_z_m);
        rotation_deg += wrap(course(b.com_vx_m_s, b.com_vz_m_s) - course(a.com_vx_m_s, a.com_vz_m_s));
    }
    if (arc_m <= 0 || std::abs(rotation_deg) < response_deg) return {};
    const double effective_radius_m = arc_m / (std::abs(rotation_deg) * pi / 180);
    return std::isfinite(effective_radius_m) ? std::optional<double>{effective_radius_m} : std::nullopt;
}

// Returns false when no later turn may take credit from this trace.
bool evaluate(TurnResult& result, const std::vector<Sample>& trace, int initial_generation) {
    const auto& turn = result.request;
    const auto start = static_cast<std::size_t>(turn.start_tick);
    const auto end = static_cast<std::size_t>(turn.end_tick);
    const auto entry = last_second(trace, start);
    const auto entry_course = course(entry.x, entry.z);
    const auto from_course = wrap(turn.from_course_deg);
    const bool entry_aligned = projection(entry.x, entry.z, from_course) + roundoff >= minimum_speed_m_s &&
        std::abs(wrap(entry_course - from_course)) <= course_limit_deg + roundoff;
    const double expected_rotation = wrap(result.target_course_deg - entry_course);
    double last_course = entry_course, rotation = 0;
    std::size_t response_tick = 0;
    std::size_t aligned_ticks = 0;
    for (auto tick = start + 1; tick <= end; ++tick) {
        if (tick >= trace.size()) {
            result.status = "incomplete_trace";
            return false;
        }
        const auto& sample = trace[tick];
        // Reset poses belong to a different body run and cannot contribute metrics.
        if (sample.body_generation == initial_generation) record_posture(result, sample, trace.front().depth_m);
        const auto stop = stop_reason(sample, initial_generation, result.target_course_deg);
        if (!stop.empty()) {
            result.status = stop;
            return false;
        }
        const double speed = std::hypot(sample.com_vx_m_s, sample.com_vz_m_s);
        if (speed >= course_speed_floor_m_s) {
            const double actual = course(sample.com_vx_m_s, sample.com_vz_m_s);
            rotation += wrap(actual - last_course);
            last_course = actual;
            if (entry_aligned && response_tick == 0 && speed + roundoff >= minimum_speed_m_s &&
                std::copysign(1., turn.turn_deg) * rotation + roundoff >= response_deg) {
                response_tick = tick;
                result.response_s = static_cast<double>(tick - start) * tick_s;
            }
        }
        const bool tracking = std::abs(rotation - expected_rotation) <= course_limit_deg + roundoff &&
            projection(sample.com_vx_m_s, sample.com_vz_m_s, result.target_course_deg) + roundoff >= minimum_speed_m_s;
        aligned_ticks = tracking ? aligned_ticks + 1 : 0;
    }

    const auto final = last_second(trace, end);
    result.final_projected_speed_m_s = projection(final.x, final.z, result.target_course_deg);
    if (std::hypot(final.x, final.z) >= course_speed_floor_m_s)
        result.final_course_error_deg = std::abs(wrap(course(final.x, final.z) - result.target_course_deg));
    if (response_tick != 0 && aligned_ticks >= window_ticks) {
        const auto aligned_from = end + 1 - aligned_ticks;
        const auto confirmed_at = aligned_from + window_ticks - 1;
        result.settle_s = static_cast<double>(confirmed_at - start) * tick_s;
        result.radius_m = radius(trace, response_tick, aligned_from);
    }
    if (!entry_aligned) result.status = "entry_not_aligned";
    else if (response_tick == 0) result.status = "no_response";
    else if (!result.settle_s) result.status = "not_settled";
    else if (*result.max_depth_error_m > depth_limit_m + roundoff || *result.max_tilt_deg > tilt_limit_deg + roundoff)
        result.status = "posture_limit";
    else result.status = "passed";
    return true;
}
}

Score score(const std::vector<Turn>& schedule, const std::vector<Sample>& trace) {
    validate(schedule, trace);
    Score result;
    std::string_view preamble_failure;
    const int initial_generation = trace.empty() ? 0 : trace.front().body_generation;
    const auto first_start = static_cast<std::size_t>(schedule.front().start_tick);
    for (std::size_t tick = 0; tick <= first_start; ++tick) {
        if (tick >= trace.size()) {
            preamble_failure = "incomplete_trace";
            break;
        }
        preamble_failure = stop_reason(trace[tick], initial_generation, wrap(schedule.front().from_course_deg));
        if (!preamble_failure.empty()) break;
    }
    bool continuous = true;
    for (const auto& turn : schedule) {
        TurnResult row{};
        row.request = turn;
        row.target_course_deg = target(turn);
        if (!continuous) row.status = "blocked";
        else if (!preamble_failure.empty()) {
            row.status = preamble_failure;
            continuous = false;
        } else continuous = evaluate(row, trace, initial_generation);
        if (row.status == "passed") ++result.passed_turns;
        result.turns.push_back(row);
    }
    result.passed = static_cast<std::size_t>(result.passed_turns) == result.turns.size();
    return result;
}
}

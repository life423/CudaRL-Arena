#include "scorer.h"
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {
using namespace pond_repeated_turn;

constexpr double pi = 3.14159265358979323846;
constexpr double seconds_per_tick = .05;
constexpr double swim_speed_m_s = .008;
constexpr double depth_m = .080;
constexpr double clearance_m = .040;
constexpr int delay_ticks = 5;
constexpr int arc_ticks = 35;

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

void expect_status(const TurnResult& result, std::string_view expected) {
    if (result.status != expected)
        throw std::runtime_error("Expected " + std::string(expected) + ", got " + std::string(result.status));
}

bool near(std::optional<double> actual, double expected, double tolerance = 1e-9) {
    return actual && std::abs(*actual - expected) < tolerance;
}

double wrap(double degrees) {
    return std::remainder(degrees, 360.0);
}

std::vector<Turn> requests() {
    return {{20, 100, 150, 60}, {100, 180, -150, -90},
            {180, 260, 120, 90}, {260, 340, -150, -60}};
}

void set_com_course(Sample& sample, double course_deg, double speed = swim_speed_m_s) {
    const double course_rad = course_deg * pi / 180;
    sample.com_vx_m_s = speed * std::cos(course_rad);
    sample.com_vz_m_s = -speed * std::sin(course_rad);
}

void set_positions(std::vector<Sample>& samples) {
    for (std::size_t i = 1; i < samples.size(); ++i) {
        auto& sample = samples[i];
        sample.com_x_m = samples[i - 1].com_x_m + sample.com_vx_m_s * seconds_per_tick;
        sample.com_z_m = samples[i - 1].com_z_m + sample.com_vz_m_s * seconds_per_tick;
    }
}

std::vector<Sample> trajectory(const std::vector<Turn>& schedule) {
    std::vector<Sample> samples;
    for (int tick = 0; tick <= schedule.back().end_tick; ++tick) {
        Sample sample{};
        sample.tick = tick;
        sample.body_generation = 1;
        sample.depth_m = depth_m;
        sample.tilt_deg = 3;
        sample.min_clearance_m = clearance_m;
        sample.clearance_certified = true;
        sample.physics_ok = true;
        double course = schedule.front().from_course_deg;
        sample.requested_course_deg = course;
        for (const auto& turn : schedule) {
            if (tick <= turn.start_tick) break;
            sample.requested_course_deg = wrap(turn.from_course_deg + turn.turn_deg);
            const double fraction = std::clamp((tick - turn.start_tick - delay_ticks) / double(arc_ticks), 0.0, 1.0);
            course = wrap(turn.from_course_deg + turn.turn_deg * fraction);
        }
        set_com_course(sample, course);
        samples.push_back(sample);
    }
    set_positions(samples);
    return samples;
}

void successful_turns_with_wrap_and_reversal() {
    for (double mirror : {1.0, -1.0}) {
        auto schedule = requests();
        for (auto& turn : schedule) {
            turn.from_course_deg *= mirror;
            turn.turn_deg *= mirror;
        }
        const auto result = score(schedule, trajectory(schedule));
        require(result.passed && result.passed_turns == 4 && result.turns.size() == 4,
                "Both mirrored trajectories must pass all four distinct requests");
        for (std::size_t i = 0; i < schedule.size(); ++i) {
            const auto& turn = result.turns[i];
            expect_status(turn, "passed");
            require(std::abs(wrap(turn.target_course_deg - schedule[i].from_course_deg - schedule[i].turn_deg)) < 1e-9,
                    "Requested turn must wrap relative to the previous requested course");
            const double magnitude = std::abs(schedule[i].turn_deg);
            const double response_tick = delay_ticks + std::ceil(10 * arc_ticks / magnitude);
            const double settle_tick = delay_ticks + std::ceil((magnitude - 5) * arc_ticks / magnitude) + 19;
            const double angular_speed_rad_s = (magnitude * pi / 180) / (arc_ticks * seconds_per_tick);
            require(near(turn.response_s, response_tick * seconds_per_tick),
                    "Response time must show when actual course first rotated 10 degrees");
            require(near(turn.settle_s, settle_tick * seconds_per_tick),
                    "Settling must confirm one second of tracking after entering the five-degree band");
            require(near(turn.radius_m, swim_speed_m_s / angular_speed_rad_s),
                    "Turning radius must agree with the synthetic speed and angular rate");
            require(near(turn.final_projected_speed_m_s, swim_speed_m_s) && near(turn.final_course_error_deg, 0),
                    "Late translation must settle onto the requested course at 8 mm/s");
            require(near(turn.min_depth_m, depth_m) && near(turn.max_depth_m, depth_m) && near(turn.max_depth_error_m, 0),
                    "Depth diagnostics must use the synthetic 80 mm depth");
            require(near(turn.max_tilt_deg, 3) && near(turn.min_clearance_m, clearance_m),
                    "Tilt and clearance must come from the accepted samples");
        }
    }
}

void head_motion_and_wrong_way_earn_no_response() {
    const auto schedule = requests();
    for (bool wrong_way : {false, true}) {
        auto samples = trajectory(schedule);
        const auto& first = schedule.front();
        std::vector<double> synthetic_head_course;
        for (int tick = first.start_tick + 1; tick <= first.end_tick; ++tick) {
            const double fraction = (tick - first.start_tick) / double(first.end_tick - first.start_tick);
            synthetic_head_course.push_back(wrap(first.from_course_deg + first.turn_deg * fraction));
            set_com_course(samples[tick], first.from_course_deg - (wrong_way ? first.turn_deg * fraction : 0));
        }
        require(near(synthetic_head_course.back(), samples[first.end_tick].requested_course_deg),
                "The synthetic head has turned to the request, independently of COM travel");
        set_positions(samples);
        const auto result = score(schedule, samples);
        require(!result.passed, "Command direction without matching whole-body motion must fail");
        expect_status(result.turns.front(), "no_response");
        require(!result.turns.front().response_s, "Wrong-way and straight paths must not fabricate response times");
    }
}

void wrong_way_loop_does_not_pass_at_matching_final_course() {
    const auto schedule = requests();
    auto samples = trajectory(schedule);
    const auto& first = schedule.front();
    for (int tick = first.start_tick + 1; tick <= first.end_tick; ++tick) {
        const int elapsed = tick - first.start_tick;
        const double fraction = std::min(elapsed / 40.0, 1.0);
        const double wrong_way_course = first.from_course_deg + (first.turn_deg - 360) * fraction;
        set_com_course(samples[tick], wrong_way_course, elapsed <= 40 ? .005 : swim_speed_m_s);
    }
    set_positions(samples);
    const auto result = score(schedule, samples);
    require(!result.passed && result.passed_turns == 3, "Only the wrong-way loop must fail");
    expect_status(result.turns.front(), "no_response");
    require(near(result.turns.front().final_course_error_deg, 0),
            "The wrong-way loop ends pointed along the requested travel course");
}

void turning_without_maintaining_the_course_fails() {
    const auto schedule = requests();
    auto samples = trajectory(schedule);
    const auto& first = schedule.front();
    const double target = wrap(first.from_course_deg + first.turn_deg);
    for (int tick = first.end_tick - 7; tick <= first.end_tick; ++tick)
        set_com_course(samples[tick], target - 40);
    set_positions(samples);
    const auto result = score(schedule, samples);
    require(!result.passed, "An earlier good interval must not replace the final settle requirement");
    expect_status(result.turns.front(), "not_settled");
    require(result.turns.front().response_s.has_value(), "Keep the confirmed response when settling fails");
}

void checks_entry_and_incomplete_trace() {
    const auto schedule = requests();
    auto unaligned = trajectory(schedule);
    for (int tick = 0; tick <= schedule.front().start_tick; ++tick)
        set_com_course(unaligned[tick], schedule.front().from_course_deg + 30);
    set_positions(unaligned);
    const auto entry = score(schedule, unaligned);
    require(!entry.passed, "A trajectory must enter the first turn aligned with the initial request");
    expect_status(entry.turns.front(), "entry_not_aligned");

    auto shortened = trajectory(schedule);
    shortened.resize(36);
    const auto incomplete = score(schedule, shortened);
    require(!incomplete.passed && incomplete.passed_turns == 0, "A shortened trace must not count as a pass");
    expect_status(incomplete.turns.front(), "incomplete_trace");
    require(!incomplete.turns.front().settle_s, "Missing final samples cannot confirm settling");
}

void stops_are_not_recovered_by_good_later_samples() {
    const auto schedule = requests();
    auto samples = trajectory(schedule);
    samples[schedule.front().start_tick + 10].min_clearance_m = 0;
    const auto result = score(schedule, samples);
    require(!result.passed && result.passed_turns == 0, "A safety stop invalidates uninterrupted success");
    expect_status(result.turns.front(), "insufficient_clearance");
    for (std::size_t i = 1; i < result.turns.size(); ++i) expect_status(result.turns[i], "blocked");
}

void reset_after_first_turn(const std::vector<Turn>& schedule, std::vector<Sample>& samples) {
    for (int tick = schedule[1].start_tick + 1; tick <= schedule.back().end_tick; ++tick)
        ++samples[tick].body_generation;
}

void reset_between_requests_preserves_only_completed_first_turn() {
    const auto schedule = requests();
    auto samples = trajectory(schedule);
    reset_after_first_turn(schedule, samples);
    const auto result = score(schedule, samples);
    require(!result.passed && result.passed_turns == 1 && result.turns.size() == 4,
            "A reset between requests must retain only the already completed first turn");
    expect_status(result.turns[0], "passed");
    expect_status(result.turns[1], "body_reset");
    require(!result.turns[1].min_depth_m && !result.turns[1].max_tilt_deg && !result.turns[1].min_clearance_m &&
                !result.turns[1].response_s && !result.turns[1].settle_s && !result.turns[1].radius_m,
            "Samples from the new body must not supply any turn diagnostics");
    for (std::size_t i = 2; i < result.turns.size(); ++i) expect_status(result.turns[i], "blocked");
}

void write_trace(const std::filesystem::path& path, const std::vector<Sample>& samples) {
    std::ofstream out(path);
    out << "tick,body_generation,requested_course_deg,com_x_m,com_z_m,com_vx_m_s,com_vz_m_s,depth_m,tilt_deg,"
           "min_clearance_m,clearance_certified,physics_ok\n" << std::setprecision(17);
    for (const auto& sample : samples) {
        out << sample.tick << ',' << sample.body_generation << ',' << sample.requested_course_deg << ','
            << sample.com_x_m << ',' << sample.com_z_m << ',' << sample.com_vx_m_s << ',' << sample.com_vz_m_s << ','
            << sample.depth_m << ',' << sample.tilt_deg << ',' << sample.min_clearance_m << ','
            << sample.clearance_certified << ',' << sample.physics_ok << '\n';
    }
    require(bool(out), "Could not write synthetic trace CSV");
}

void write_fixtures(const std::filesystem::path& directory) {
    require(std::filesystem::create_directories(directory), "Fixture export requires a fresh output directory");
    const auto schedule = requests();
    std::ofstream definition(directory / "schedule.csv");
    definition << "start_tick,end_tick,from_course_deg,turn_deg\n";
    for (const auto& turn : schedule)
        definition << turn.start_tick << ',' << turn.end_tick << ',' << turn.from_course_deg << ',' << turn.turn_deg << '\n';
    require(bool(definition), "Could not write synthetic schedule CSV");

    const auto passing = trajectory(schedule);
    write_trace(directory / "pass.csv", passing);
    auto straight = passing;
    for (int tick = schedule.front().start_tick + 1; tick <= schedule.front().end_tick; ++tick)
        set_com_course(straight[tick], schedule.front().from_course_deg);
    set_positions(straight);
    write_trace(directory / "straight.csv", straight);

    auto contact = passing;
    const int break_tick = schedule.front().start_tick + 10;
    contact[break_tick].min_clearance_m = 0;
    write_trace(directory / "clearance.csv", contact);

    auto reset = passing;
    reset_after_first_turn(schedule, reset);
    write_trace(directory / "body-reset.csv", reset);

    auto incomplete = passing;
    incomplete.resize(36);
    write_trace(directory / "incomplete.csv", incomplete);
}
} // namespace

int main(int argc, char** argv) {
    try {
        require(argc == 1 || (argc == 3 && std::string_view(argv[1]) == "--write-fixtures"),
                "Usage: pond_repeated_turn_tests [--write-fixtures DIR]");
        successful_turns_with_wrap_and_reversal();
        head_motion_and_wrong_way_earn_no_response();
        wrong_way_loop_does_not_pass_at_matching_final_course();
        turning_without_maintaining_the_course_fails();
        checks_entry_and_incomplete_trace();
        stops_are_not_recovered_by_good_later_samples();
        reset_between_requests_preserves_only_completed_first_turn();
        if (argc == 3) write_fixtures(argv[2]);
        std::cout << "Repeated turn synthetic checks passed. Physics steps: 0. Optimizer updates: 0.\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

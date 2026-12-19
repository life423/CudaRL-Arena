#pragma once

#include "rl/flexible_tail_fast_steering.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace stall_map {

// Initial fixture transform only. Angular velocity is an axial vector.
// Keep this mapping consistent with the phase-aware feedback verifier.
inline cudarl::flexible_tail::NavigationWorld reflect_world(cudarl::flexible_tail::NavigationWorld world) {
    using Choice = cudarl::flexible_tail::Choice;
    const auto swap_turn = [](Choice c) {
        return c == Choice::TurnLeft ? Choice::TurnRight :
               c == Choice::TurnRight ? Choice::TurnLeft : c;
    };
    auto& motion = world.motion;
    auto& body = motion.body;
    body.position.z = -body.position.z;
    body.orientation.x = -body.orientation.x;
    body.orientation.y = -body.orientation.y;
    for (int axis : {0, 2}) body.angle[axis] = -body.angle[axis];
    for (int i : {2, 3, 4, 6, 8}) body.velocity[i] = -body.velocity[i];
    for (auto& p : motion.history) p.z = -p.z;
    motion.last_targets[0] = -motion.last_targets[0];
    motion.entry_course.z = -motion.entry_course.z;
    motion.turn_radians = -motion.turn_radians;
    auto& r = motion.request;
    r.origin_m.z = -r.origin_m.z;
    r.heading.z = -r.heading.z;
    r.terminal_velocity_m_s.z = -r.terminal_velocity_m_s.z;
    r.choice = swap_turn(r.choice);
    for (auto& leg : world.legs) {
        leg.goal_m.z = -leg.goal_m.z;
        leg.heading.z = -leg.heading.z;
        leg.choice = swap_turn(leg.choice);
    }
    return world;
}

namespace mirror_detail {
namespace ft = cudarl::flexible_tail;
namespace p = cudarl::physics;
constexpr int controls = 300;
constexpr double tolerance = 1e-6;
struct Archived { p::V com; float yaw, pitch; };
using Traces = std::array<std::vector<Archived>, 8>;

inline std::string name(int index) {
    return "phase_" + std::to_string(index / 2) + (index % 2 ? "_left_30" : "_right_30");
}

// The archived native export uses plain, unquoted numeric fields.
inline Traces targets(const std::filesystem::path& file) {
    std::ifstream in(file);
    std::string line;
    constexpr std::string_view prefix =
        "case,policy,control,time_s,com_x_m,com_y_m,com_z_m,course_error_deg,rolling_speed_mm_s,"
        "projected_rolling_mm_s,applied_yaw_offset,yaw_target,pitch_target,fault,";
    if (!std::getline(in, line) || line.compare(0, prefix.size(), prefix) != 0)
        throw std::runtime_error("Unexpected archived controls header");
    Traces traces;
    std::array<std::string, 8> tags;
    for (int i = 0; i < 8; ++i) tags[i] = name(i) + ",candidate,";
    const auto number = [](std::string_view s) {
        float value{};
        const auto end = s.data() + s.size();
        const auto result = std::from_chars(s.data(), end, value);
        if (result.ec != std::errc{} || result.ptr != end || !std::isfinite(value))
            throw std::runtime_error("Invalid archived control value");
        return value;
    };
    while (std::getline(in, line)) {
        for (int i = 0; i < 8; ++i) {
            auto& trace = traces[i];
            if (trace.size() >= controls || line.compare(0, tags[i].size(), tags[i])) continue;
            std::string_view rest(line);
            std::array<std::string_view, 14> field;
            for (auto& f : field) {
                const auto end = rest.find(',');
                if (end == std::string_view::npos) throw std::runtime_error("Short archived control");
                f = rest.substr(0, end);
                rest.remove_prefix(end + 1);
            }
            if (field[2] != std::to_string(trace.size() + 1) || field[13] != "0")
                throw std::runtime_error("Missing, duplicate or faulted archived control");
            trace.push_back({{number(field[4]), number(field[5]), number(field[6])},
                             number(field[11]), number(field[12])});
            break;
        }
    }
    for (const auto& t : traces)
        if (t.size() != controls) throw std::runtime_error("Missing six-second archived prefix");
    return traces;
}

struct Frame { p::BodyState body; p::V com; };
struct Path {
    int attempted = 0, accepted = 0;
    double min_gap = 1.;
    std::array<Frame, ft::turn_substeps_per_control + 1> frames;

    bool begin(const ft::TurnWorld& world, const cudarl::pond_geometry_v1::Parameters& pond) {
        const auto pose = ft::snapshot(world.body);
        min_gap = ft::submerged_gap_m(pond, world.body, pose);
        return min_gap > 0 && pose.tilt_deg <= ft::fast::envelope_tilt_deg &&
            std::abs(world.request.origin_m.y - pose.com_m.y) <= ft::fast::envelope_depth_error_m;
    }

    bool step(ft::TurnWorld& world, const Archived& row, bool mirror,
              const cudarl::pond_geometry_v1::Parameters& pond) {
        const float command[ft::motor_outputs]{mirror ? -row.yaw : row.yaw, row.pitch};
        int samples = 0;
        const auto s = ft::step_turn_control(world, command, pond, [&](const ft::Snapshot& pose) {
            frames.at(samples++) = {world.body, pose.com_m};
        });
        attempted += s.attempted_substeps;
        accepted += s.accepted_substeps;
        min_gap = std::min(min_gap, double(s.min_gap_m));
        return !s.fault && s.accepted_substeps == ft::turn_substeps_per_control &&
            samples == ft::turn_substeps_per_control + 1 && s.min_gap_m > 0 &&
            s.max_tilt_deg <= ft::fast::envelope_tilt_deg &&
            s.max_depth_error_m <= ft::fast::envelope_depth_error_m;
    }
};

struct Errors {
    double scaled = 0, com = 0, archive = 0;
    void compare(float a, float b) {
        // Signed zero is equivalent. NaN must never silently pass std::max.
        if (!std::isfinite(a) || !std::isfinite(b)) throw std::runtime_error("Nonfinite twin state");
        scaled = std::max(scaled, std::abs(double(a) - b) /
            std::max({1., std::abs(double(a)), std::abs(double(b))}));
    }
    void pair(const Frame& source, const Frame& twin) {
        const auto& a = source.body;
        const auto& b = twin.body;
        compare(a.position.x, b.position.x);
        compare(a.position.y, b.position.y);
        compare(-a.position.z, b.position.z);
        const auto q = a.orientation, r = b.orientation;
        const float sign = (-q.x*r.x - q.y*r.y + q.z*r.z + q.w*r.w) < 0 ? -1.f : 1.f;
        compare(-q.x, sign*r.x); compare(-q.y, sign*r.y);
        compare(q.z, sign*r.z); compare(q.w, sign*r.w);
        for (int i = 0; i < 4; ++i) compare(i % 2 ? a.angle[i] : -a.angle[i], b.angle[i]);
        for (int i = 0; i < p::dofs; ++i) {
            const bool odd = i == 2 || i == 3 || i == 4 || i == 6 || i == 8;
            compare(odd ? -a.velocity[i] : a.velocity[i], b.velocity[i]);
        }
        compare(a.work, b.work); compare(a.travel, b.travel);
        auto reflected = source.com;
        reflected.z = -reflected.z;
        if (!p::finite_vector(reflected) || !p::finite_vector(twin.com))
            throw std::runtime_error("Nonfinite twin COM");
        com = std::max(com, double(p::norm(reflected - twin.com)));
    }
};
} // namespace mirror_detail

// Fixed-target diagnostic only. No actor calls or feedback-driven commands.
inline void verify_twins(const std::vector<cudarl::flexible_tail::NavigationWorld>& turns,
                         const std::filesystem::path& controls_csv,
                         const std::filesystem::path& output,
                         const cudarl::pond_geometry_v1::Parameters& pond) {
    namespace m = mirror_detail;
    namespace fast = cudarl::flexible_tail::fast;
    if (turns.size() != 8 || std::filesystem::exists(output / "twins.csv"))
        throw std::runtime_error("Wrong twin fixtures or existing twin report");
    const auto traces = m::targets(controls_csv);
    std::ofstream out(output / "twins.csv");
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out << "case,attempted_source,attempted_twin,accepted_source,accepted_twin,max_scaled_error,"
           "max_com_error_m,max_archive_com_error_m,min_source_gap_m,min_twin_gap_m,pass,reason\n"
        << std::setprecision(12);
    for (int i = 0; i < 8; ++i) {
        const auto& start = turns[2 * (i / 2)];
        const float angle = (i % 2 ? 30.f : -30.f) * (cudarl::flexible_tail::pi / 180.f);
        fast::World source{}, twin{};
        fast::initialize(source, start, angle, fast::FeedbackMode::PhaseAware);
        fast::initialize(twin, reflect_world(start), -angle, fast::FeedbackMode::PhaseAware);
        auto& a = source.navigation.motion;
        auto& b = twin.navigation.motion;
        m::Path left{}, right{};
        m::Errors error;
        const auto report = [&](bool pass, const char* reason) {
            out << m::name(i) << ',' << left.attempted << ',' << right.attempted << ','
                << left.accepted << ',' << right.accepted << ',' << error.scaled << ','
                << error.com << ',' << error.archive << ',' << left.min_gap << ',' << right.min_gap
                << ',' << int(pass) << ',' << reason << '\n' << std::flush;
        };
        try {
            if (source.fault || twin.fault || !left.begin(a, pond) || !right.begin(b, pond))
                throw std::runtime_error("Twin initial state failed");
            for (const auto& row : traces[i]) {
                if (!left.step(a, row, false, pond)) throw std::runtime_error("Source native gate failed");
                if (!right.step(b, row, true, pond)) throw std::runtime_error("Twin native gate failed");
                // Index 0 is the shared pre-control sample, 1..16 are new accepted substeps.
                for (std::size_t j = 0; j < left.frames.size(); ++j)
                    error.pair(left.frames[j], right.frames[j]);
                error.archive = std::max(error.archive, double(cudarl::physics::norm(left.frames.back().com - row.com)));
                if (error.scaled > m::tolerance || error.com > m::tolerance)
                    throw std::runtime_error("Reflection tolerance exceeded");
                if (error.archive > m::tolerance) throw std::runtime_error("Archived COM tolerance exceeded");
            }
        } catch (const std::exception& e) {
            report(false, e.what());
            throw;
        }
        report(true, "ok");
    }
}
} // namespace stall_map

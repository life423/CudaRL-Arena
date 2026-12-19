#include <algorithm>
#include <charconv>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {
constexpr double control_seconds = 0.05;
constexpr int horizon = 240, lift_window = 10, upright_window = 20, swim_window = 80;
constexpr double clear_m = 0.001, depth_limit_m = 0.001, tilt_limit_deg = 10.0;
constexpr double useful_speed_m_s = 0.006, overlap_limit_m = 0.0005;

struct Sample {
    int control;
    bool accepted;
    double forward_m, vx, vz, depth_m, tilt_deg, gap_m;
    double potential_J, spring_work_J, damping_loss_J;
};

enum class Outcome {
    Incomplete, RejectedControl, NoContact, ContinuedGrounding, SeparationUnconfirmed,
    LiftOffWithoutUpright, UprightWithoutSwimming, SwimmingLost, Recovered
};

const char* name(Outcome outcome) {
    switch (outcome) {
    case Outcome::Incomplete: return "incomplete";
    case Outcome::RejectedControl: return "rejected_control";
    case Outcome::NoContact: return "no_contact";
    case Outcome::ContinuedGrounding: return "continued_grounding";
    case Outcome::SeparationUnconfirmed: return "separation_unconfirmed";
    case Outcome::LiftOffWithoutUpright: return "lift_off_without_upright";
    case Outcome::UprightWithoutSwimming: return "upright_without_swimming";
    case Outcome::SwimmingLost: return "swimming_lost";
    case Outcome::Recovered: return "recovered";
    }
    throw std::logic_error("Unknown outcome");
}

struct Result {
    Outcome outcome = Outcome::Incomplete;
    int first_contact = 0, last_contact = 0, separation = 0, lift_off = 0, upright = 0;
    int swimming = 0, first_transport_loss = 0;
    double late_projected_m_s = 0;
};

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

double projected_speed(const std::vector<Sample>& trace, std::size_t end) {
    return (trace[end].forward_m - trace[end - swim_window].forward_m) /
           (swim_window * control_seconds);
}

Result score(const std::vector<Sample>& trace) {
    require(!trace.empty(), "Empty trace");
    Result result;
    std::vector<bool> contact;
    double previous_spring = 0, previous_damping = 0;
    bool had_transport = false;

    for (std::size_t i = 0; i < trace.size(); ++i) {
        const auto& s = trace[i];
        require(s.control == static_cast<int>(i) + 1, "Missing, reordered, or stitched control");
        if (!s.accepted) {
            result.outcome = Outcome::RejectedControl;
            return result;
        }
        require(s.gap_m >= -overlap_limit_m && s.potential_J >= 0 &&
                s.damping_loss_J >= previous_damping && s.depth_m >= 0 &&
                s.tilt_deg >= 0 && s.tilt_deg <= 180, "Invalid accepted sample");
        const bool active = s.potential_J > 0 || s.spring_work_J != previous_spring ||
                            s.damping_loss_J > previous_damping;
        contact.push_back(active);
        previous_spring = s.spring_work_J;
        previous_damping = s.damping_loss_J;
        if (active) {
            if (!result.first_contact) result.first_contact = s.control;
            result.last_contact = s.control;
        }
        if (i >= swim_window) {
            const double speed = projected_speed(trace, i);
            if (speed >= useful_speed_m_s) had_transport = true;
            else if (had_transport && !result.first_transport_loss) result.first_transport_loss = s.control;
        }
    }

    if (!result.first_contact) {
        result.outcome = Outcome::NoContact;
        return result;
    }
    const auto end = static_cast<std::size_t>(result.first_contact - 1 + horizon);
    if (end >= trace.size()) return result;
    result.late_projected_m_s = projected_speed(trace, end);

    int clear_ticks = 0, upright_ticks = 0, swim_ticks = 0;
    bool swimming_at_deadline = false, had_swimming = false;
    for (std::size_t i = static_cast<std::size_t>(result.first_contact - 1); i <= end; ++i) {
        const auto& s = trace[i];
        if (contact[i] || s.gap_m <= 0) {
            result.separation = result.lift_off = result.upright = result.swimming = 0;
        } else if (!result.separation) {
            result.separation = s.control;
        }
        const bool clear = !contact[i] && s.gap_m >= clear_m;
        const bool upright = clear && s.tilt_deg <= tilt_limit_deg;
        clear_ticks = clear ? clear_ticks + 1 : 0;
        upright_ticks = upright ? upright_ticks + 1 : 0;
        swim_ticks = upright && s.depth_m <= depth_limit_m ? swim_ticks + 1 : 0;
        if (clear_ticks == lift_window && !result.lift_off) result.lift_off = s.control;
        if (upright_ticks == upright_window && !result.upright) result.upright = s.control;
        swimming_at_deadline = swim_ticks >= swim_window &&
                               projected_speed(trace, i) >= useful_speed_m_s;
        if (swimming_at_deadline) {
            had_swimming = true;
            if (!result.swimming) result.swimming = s.control;
        }
    }

    if (swimming_at_deadline) result.outcome = Outcome::Recovered;
    else if (had_swimming) result.outcome = Outcome::SwimmingLost;
    else if (!result.lift_off) result.outcome = contact[end] ? Outcome::ContinuedGrounding
                                                            : Outcome::SeparationUnconfirmed;
    else if (!result.upright) result.outcome = Outcome::LiftOffWithoutUpright;
    else result.outcome = Outcome::UprightWithoutSwimming;
    return result;
}

// Pinned runtime-check CSV has plain fields with no quoting or escaped commas.
std::vector<std::string_view> fields(std::string_view line) {
    if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
    std::vector<std::string_view> result;
    std::size_t comma;
    while ((comma = line.find(',')) != std::string_view::npos) {
        result.push_back(line.substr(0, comma));
        line.remove_prefix(comma + 1);
    }
    result.push_back(line);
    return result;
}

template <typename T>
T number(std::string_view text) {
    require(!text.empty(), "Empty numeric CSV field");
    T value{};
    const auto parsed = std::from_chars(text.data(), text.data() + text.size(), value);
    require(parsed.ec == std::errc{} && parsed.ptr == text.data() + text.size() &&
            std::isfinite(static_cast<double>(value)), "Invalid numeric CSV field");
    return value;
}

std::vector<Sample> read_trace(const char* path, std::string_view suite,
                               std::string_view case_id, std::string_view world) {
    std::ifstream stream(path);
    require(stream.good(), "Cannot open trace CSV");
    std::string header_line;
    require(static_cast<bool>(std::getline(stream, header_line)), "Missing CSV header");
    const auto header = fields(header_line);
    const auto column = [&header](std::string_view key) {
        const auto found = std::find(header.begin(), header.end(), key);
        require(found != header.end() && std::find(found + 1, header.end(), key) == header.end(),
                "Missing or duplicate CSV column");
        return static_cast<std::size_t>(found - header.begin());
    };
    const auto suite_col = column("suite"), case_col = column("case"), world_col = column("world");
    const auto control = column("control"), accepted = column("accepted");
    const auto forward = column("forward_m"), vx = column("COM_vx"), vz = column("COM_vz");
    const auto depth = column("depth_m"), tilt = column("tilt_deg"), gap = column("minimum_control_gap_m");
    const auto potential = column("contact_potential_J"), spring = column("contact_spring_work_J"),
               damping = column("contact_damping_loss_J");
    const std::string prefix = std::string(suite) + ',' + std::string(case_id) + ',' + std::string(world) + ',';
    const bool prefix_columns = suite_col == 0 && case_col == 1 && world_col == 2;

    std::vector<Sample> trace;
    std::string line;
    while (std::getline(stream, line)) {
        if (prefix_columns && line.compare(0, prefix.size(), prefix) != 0) continue;
        const auto row = fields(line);
        require(row.size() == header.size(), "Malformed CSV row");
        if (row[suite_col] != suite || row[case_col] != case_id || row[world_col] != world) continue;
        require(row[accepted] == "0" || row[accepted] == "1", "Invalid accepted flag");
        if (row[accepted] == "0") {
            trace.push_back({number<int>(row[control]), false, 0, 0, 0, 0, 0, 0, 0, 0, 0});
            continue;
        }
        trace.push_back({number<int>(row[control]), true, number<double>(row[forward]),
                         number<double>(row[vx]), number<double>(row[vz]), number<double>(row[depth]),
                         number<double>(row[tilt]), number<double>(row[gap]), number<double>(row[potential]),
                         number<double>(row[spring]), number<double>(row[damping])});
    }
    require(stream.eof(), "Error reading trace CSV");
    return trace;
}

std::vector<Sample> synthetic(bool grounded, double tilt, double speed) {
    std::vector<Sample> trace;
    double forward = 0;
    for (int control = 1; control <= horizon + 1; ++control) {
        const bool touching = control == 1 || grounded;
        forward += speed * control_seconds;
        const double body_tilt = touching ? 30 : tilt;
        trace.push_back({control, true, forward, speed, 0, body_tilt > 10 ? 0.025 : 0.0005, body_tilt,
                         touching ? -0.0001 : 0.006, touching ? 1e-9 : 0, 0, 0});
    }
    return trace;
}

void self_test() {
    const auto recovered = score(synthetic(false, 4, 0.008));
    require(recovered.outcome == Outcome::Recovered && recovered.separation == 2 &&
            recovered.lift_off == 11 && recovered.upright == 21 && recovered.swimming == 81,
            "Clean recovery stages");
    const auto grounded = score(synthetic(true, 4, 0.008));
    require(grounded.outcome == Outcome::ContinuedGrounding && !grounded.lift_off && !grounded.swimming,
            "Grounded motion must not qualify");
    const auto stalled = score(synthetic(false, 117, 0.00057));
    require(stalled.outcome == Outcome::LiftOffWithoutUpright && stalled.lift_off && !stalled.upright &&
            !stalled.swimming, "Tilted stall must not qualify after lifting off");
    auto recontact = synthetic(false, 4, 0.008);
    recontact.back().potential_J = 1e-9;
    recontact.back().gap_m = -0.0001;
    require(score(recontact).outcome == Outcome::SwimmingLost, "Recontact must invalidate the final swim");
    auto short_trace = synthetic(false, 4, 0.008);
    short_trace.pop_back();
    require(score(short_trace).outcome == Outcome::Incomplete, "Short trace must not qualify");
    auto no_contact = synthetic(false, 4, 0.008);
    no_contact.front().potential_J = 0;
    no_contact.front().gap_m = 0.006;
    require(score(no_contact).outcome == Outcome::NoContact, "Ordinary swimming must not qualify as recovery");
    auto rejected = synthetic(false, 4, 0.008);
    rejected.back().accepted = false;
    require(score(rejected).outcome == Outcome::RejectedControl, "Rejected control must invalidate recovery");
    std::cout << "Passed clean recovery, continued grounding, tilted stall, late recontact, "
                 "short trace, no contact and rejected control.\n";
}

void report(const std::vector<Sample>& trace, const Result& result) {
    const auto event = [](const char* label, int control) {
        std::cout << label << '=';
        if (control) std::cout << control * control_seconds << '\n';
        else std::cout << "unobserved\n";
    };
    std::cout << std::fixed << std::setprecision(6) << "outcome=" << name(result.outcome) << '\n';
    event("first_contact_s", result.first_contact);
    event("last_contact_s", result.last_contact);
    event("first_four_second_transport_loss_s", result.first_transport_loss);
    event("separation_s", result.separation);
    event("lift_off_confirmed_s", result.lift_off);
    event("upright_confirmed_s", result.upright);
    event("swimming_confirmed_s", result.swimming);
    if (result.first_contact && trace.back().control >= result.first_contact + horizon &&
        result.outcome != Outcome::RejectedControl)
        std::cout << "deadline_four_second_projected_mm_s=" << 1000 * result.late_projected_m_s << '\n';
    if (trace.back().accepted) {
        const auto& last = trace.back();
        std::cout << "trace_end_s=" << last.control * control_seconds << '\n'
                  << "trace_end_horizontal_mm_s=" << 1000 * std::hypot(last.vx, last.vz) << '\n'
                  << "trace_end_tilt_deg=" << last.tilt_deg << '\n'
                  << "trace_end_depth_error_mm=" << 1000 * last.depth_m << '\n'
                  << "trace_end_control_gap_mm=" << 1000 * last.gap_m << '\n';
    }
}
} // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string_view(argv[1]) == "--self-test") {
            self_test();
            return 0;
        }
        require(argc == 5, "Usage: pond_recovery_check --self-test | <controls.csv> <suite> <case> <world>");
        const auto trace = read_trace(argv[1], argv[2], argv[3], argv[4]);
        const auto result = score(trace);
        report(trace, result);
        return result.outcome == Outcome::Recovered ? 0 : 2;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

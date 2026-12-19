#include "scorer.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <locale>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {
using pond_repeated_turn::Sample;
using pond_repeated_turn::Score;
using pond_repeated_turn::Turn;

template <std::size_t Columns>
class Csv {
public:
    Csv(const char* path, std::string_view header) : path_(path), input_(path, std::ios::binary) {
        if (!input_.is_open()) {
            throw std::runtime_error("Cannot open " + path_);
        }
        if (!read_line() || line_ != header) {
            fail("expected header " + std::string(header));
        }
    }

    bool next() {
        if (!read_line()) {
            return false;
        }
        std::string_view remaining = line_;
        for (std::size_t column = 0; column < Columns - 1; ++column) {
            const auto delimiter = remaining.find(',');
            if (delimiter == std::string_view::npos) {
                fail("too few columns");
            }
            fields_[column] = remaining.substr(0, delimiter);
            remaining.remove_prefix(delimiter + 1);
        }
        if (remaining.find(',') != std::string_view::npos) {
            fail("too many columns");
        }
        fields_.back() = remaining;
        return true;
    }

    template <typename Number>
    Number number(std::size_t column) const {
        std::istringstream field{std::string(fields_[column])};
        field.imbue(std::locale::classic());
        Number value{};
        field >> std::noskipws >> value;
        if (!field || !field.eof() || !std::isfinite(value)) {
            fail("invalid number in column " + std::to_string(column + 1));
        }
        return value;
    }

    bool flag(std::size_t column) const {
        const auto value = fields_[column];
        if (value != "0" && value != "1") {
            fail("expected 0 or 1 in column " + std::to_string(column + 1));
        }
        return value == "1";
    }

private:
    bool read_line() {
        if (!std::getline(input_, line_)) {
            if (input_.bad() || !input_.eof()) {
                fail("read failed");
            }
            return false;
        }
        ++line_number_;
        if (!line_.empty() && line_.back() == '\r') {
            line_.pop_back();
        }
        return true;
    }

    [[noreturn]] void fail(const std::string& message) const {
        throw std::runtime_error(path_ + ':' + std::to_string(line_number_) + ": " + message);
    }

    std::string path_;
    std::ifstream input_;
    std::string line_;
    std::size_t line_number_ = 0;
    std::array<std::string_view, Columns> fields_{};
};

std::vector<Turn> load_schedule(const char* path) {
    Csv<4> csv(path, "start_tick,end_tick,from_course_deg,turn_deg");
    std::vector<Turn> schedule;
    while (csv.next()) {
        schedule.push_back({csv.number<int>(0), csv.number<int>(1),
                            csv.number<double>(2), csv.number<double>(3)});
    }
    if (schedule.empty()) {
        throw std::runtime_error(std::string(path) + ": schedule contains no turns");
    }
    return schedule;
}

std::vector<Sample> load_trace(const char* path) {
    Csv<12> csv(path, "tick,body_generation,requested_course_deg,com_x_m,com_z_m,com_vx_m_s,"
                      "com_vz_m_s,depth_m,tilt_deg,min_clearance_m,clearance_certified,physics_ok");
    std::vector<Sample> trace;
    while (csv.next()) {
        trace.push_back({csv.number<int>(0), csv.number<int>(1), csv.number<double>(2),
                         csv.number<double>(3), csv.number<double>(4), csv.number<double>(5),
                         csv.number<double>(6), csv.number<double>(7), csv.number<double>(8),
                         csv.number<double>(9), csv.flag(10), csv.flag(11)});
    }
    return trace;
}

void write_metric(std::ostream& out, const char* name, std::optional<double> value) {
    out << ",\"" << name << "\":";
    if (value && std::isfinite(*value)) {
        out << *value;
    } else {
        out << "null";
    }
}

void write_result(std::ostream& out, const Score& result) {
    out.imbue(std::locale::classic());
    out << std::setprecision(std::numeric_limits<double>::max_digits10) << std::boolalpha;
    out << "{\"passed\":" << result.passed << ",\"passed_turns\":" << result.passed_turns
        << ",\"total_turns\":" << result.turns.size() << ",\"turns\":[";
    for (std::size_t i = 0; i < result.turns.size(); ++i) {
        const auto& turn = result.turns[i];
        out << (i == 0 ? "{" : ",{")
            << "\"start_tick\":" << turn.request.start_tick << ",\"end_tick\":" << turn.request.end_tick
            << ",\"from_course_deg\":" << turn.request.from_course_deg << ",\"turn_deg\":" << turn.request.turn_deg
            << ",\"status\":" << std::quoted(std::string(turn.status));
        write_metric(out, "target_course_deg", turn.target_course_deg);
        write_metric(out, "response_s", turn.response_s);
        write_metric(out, "settle_s", turn.settle_s);
        write_metric(out, "radius_m", turn.radius_m);
        write_metric(out, "final_projected_speed_m_s", turn.final_projected_speed_m_s);
        write_metric(out, "final_course_error_deg", turn.final_course_error_deg);
        write_metric(out, "min_depth_m", turn.min_depth_m);
        write_metric(out, "max_depth_m", turn.max_depth_m);
        write_metric(out, "max_depth_error_m", turn.max_depth_error_m);
        write_metric(out, "max_tilt_deg", turn.max_tilt_deg);
        write_metric(out, "min_clearance_m", turn.min_clearance_m);
        out << '}';
    }
    out << "]}\n";
}
} // namespace

int main(int argc, char** argv) {
    if (argc != 3) {
        std::cerr << "Usage: pond_repeated_turn_check <schedule.csv> <trace.csv>\n";
        return 2;
    }
    try {
        const auto schedule = load_schedule(argv[1]);
        const auto trace = load_trace(argv[2]);
        const auto result = pond_repeated_turn::score(schedule, trace);
        write_result(std::cout, result);
        return result.passed ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 2;
    }
}

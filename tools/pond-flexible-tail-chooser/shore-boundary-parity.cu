#include "cuda/cuda_memory.h"
#include "habitat_config.h"
#include "rl/flexible_tail_shore_boundary.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <vector>

namespace tail = cudarl::flexible_tail;
namespace physics = cudarl::physics;
namespace shore = tail::shore_boundary;
using Clock = std::chrono::steady_clock;

struct Fixture {
    physics::BodyState body;
    tail::Snapshot pose;
    tail::BeatCourseSample now, past;
};
struct Measurement { int source; float loss_s, cost_per_s; };

CUDARL_HD Measurement measure(const Fixture& fixture, const cudarl::pond_geometry_v1::Parameters& pond) {
    const auto risk = shore::estimate(fixture.body, fixture.pose, pond, fixture.now, fixture.past);
    return {static_cast<int>(risk.estimate), risk.seconds_to_loss, risk.cost_per_second()};
}
__global__ void compare(const Fixture* fixtures, int count, cudarl::pond_geometry_v1::Parameters pond, Measurement* result) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < count) result[i] = measure(fixtures[i], pond);
}

int main() try {
    std::vector<Fixture> fixtures;
    int matched_x[2]{};
    for (int x_mm=500; x_mm<=660; ++x_mm) {
        Fixture f{};
        f.body.position = physics::V{.001f*x_mm, -.080f, 0}/physics::scale;
        f.body.orientation = physics::axis_rotation({0,1,0}, tail::pi/2);
        f.pose = tail::snapshot(f.body);
        const double gap = tail::submerged_gap_m(larger_pond, f.body, f.pose);
        if (gap <= 0 || gap > .030f) continue;
        if (x_mm==586 || x_mm==598) ++matched_x[x_mm==598];
        fixtures.push_back(f); // No reliable current course.
        f.now.velocity_m_s = {0, 0, -.012f};
        f.now.reliable = true;
        fixtures.push_back(f); // Straight fallback.
        for (float rate : {.10f, -.10f}) {
            f.past = f.now;
            f.past.velocity_m_s = physics::axis_rotation({0,1,0}, -.5f*rate).rotate(f.now.velocity_m_s);
            fixtures.push_back(f);
        }
    }
    if (!matched_x[0] || !matched_x[1]) throw std::runtime_error("The two archived fixtures are missing");
    std::vector<Measurement> cpu(fixtures.size()), cuda(fixtures.size());
    const auto start = Clock::now();
    for (size_t i=0; i<fixtures.size(); ++i) cpu[i] = measure(fixtures[i], larger_pond);
    const double cpu_ms = std::chrono::duration<double,std::milli>(Clock::now() - start).count();

    const auto gpu_wall = Clock::now();
    cudaDeviceProp device{};
    CUDA_CHECK_THROW(cudaGetDeviceProperties(&device, 0));
    device_ptr<Fixture> input(fixtures.size());
    device_ptr<Measurement> output(fixtures.size());
    input.copy_from_host(fixtures.data(), fixtures.size());
    cudaEvent_t begin{}, end{};
    CUDA_CHECK_THROW(cudaEventCreate(&begin));
    CUDA_CHECK_THROW(cudaEventCreate(&end));
    CUDA_CHECK_THROW(cudaEventRecord(begin));
    compare<<<(int(fixtures.size())+63)/64,64>>>(input.get(), int(fixtures.size()), larger_pond, output.get());
    CUDA_CHECK_THROW(cudaGetLastError());
    CUDA_CHECK_THROW(cudaEventRecord(end));
    CUDA_CHECK_THROW(cudaEventSynchronize(end));
    float kernel_ms=0;
    CUDA_CHECK_THROW(cudaEventElapsedTime(&kernel_ms, begin, end));
    output.copy_to_host(cuda.data(), cuda.size());
    CUDA_CHECK_THROW(cudaEventDestroy(end));
    CUDA_CHECK_THROW(cudaEventDestroy(begin));
    const double device_wall_ms = std::chrono::duration<double,std::milli>(Clock::now()-gpu_wall).count();

    int source_counts[3]{};
    float max_cost_error=0, max_time_error=0;
    constexpr double normalized_tolerance=1e-4; // Existing curved forecast parity gate.
    for (size_t i=0; i<cpu.size(); ++i) {
        const auto a=cpu[i], b=cuda[i];
        if (a.source!=b.source || b.source<0 || b.source>2 ||
            !(b.cost_per_s>=0 && b.cost_per_s<=shore::max_cost_per_second) ||
            !std::isfinite(b.loss_s)) throw std::runtime_error("CUDA forecast source, bounds or time failed");
        ++source_counts[b.source];
        max_cost_error=std::max(max_cost_error,std::abs(a.cost_per_s-b.cost_per_s));
        max_time_error=std::max(max_time_error,std::abs(a.loss_s-b.loss_s));
    }
    if (max_cost_error>normalized_tolerance*shore::max_cost_per_second ||
        max_time_error>normalized_tolerance*shore::horizon_s) throw std::runtime_error("Forecast parity failed");
    std::cout << std::setprecision(9) << "{\"pass\":true,\"device\":\"" << device.name
              << "\",\"matched_cases\":" << fixtures.size() << ",\"no_course\":" << source_counts[0]
              << ",\"straight\":" << source_counts[1] << ",\"measured_curve\":" << source_counts[2]
              << ",\"normalized_tolerance\":" << normalized_tolerance << ",\"max_cost_per_s_difference\":" << max_cost_error
              << ",\"max_forecast_time_difference_s\":" << max_time_error << ",\"CPU_measurement_ms\":" << cpu_ms
              << ",\"GPU_kernel_ms\":" << kernel_ms << ",\"GPU_including_setup_and_transfers_ms\":" << device_wall_ms
              << ",\"physics_steps\":0,\"optimizer_updates\":0}\n";
} catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }

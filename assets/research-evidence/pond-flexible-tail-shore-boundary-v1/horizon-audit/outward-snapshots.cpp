#include "habitat_config.h"
#include "rl/flexible_tail_rate_chooser.h"
#include <iomanip>
#include <iostream>

// Read only the exact native decision captures from the frozen-motor warning
// study. The caller joins rows by filename with its recorded 0 deg/s continuation.
int main(int argc, char** argv) try {
    using namespace cudarl;
    namespace tail = flexible_tail;
    if (argc < 2) return 2;
    std::cout << std::setprecision(10) << "file,control,actual_speed_mm_s,straight_ttc_s,loss_s_capped24,measured_rate_deg_s\n";
    for (int i=1; i<argc; ++i) {
        const auto bytes=checkpoint::read(argv[i]);
        checkpoint::Reader in{bytes};
        if (in.value<uint32_t>()!=1) throw std::runtime_error("Unexpected native capture version");
        const auto w=in.value<tail::rate_chooser::World>();
        in.finish();
        if (!tail::rate_chooser::ready(w)) throw std::runtime_error("Not a chooser decision");
        const auto now=tail::fast::feedback_sample(w.motor);
        const auto curve=tail::curved_bank::observe(w.motor,larger_pond);
        float fields[tail::bank::inputs];
        tail::bank::observe(w.motor.navigation.motion.body,w.pose,larger_pond,now.velocity_m_s,now.reliable,fields);
        if (!curve.valid || fields[tail::bank::TransportTimeValid]==0)
            throw std::runtime_error("Missing forecast history or certified straight transport time");
        std::cout << argv[i] << ',' << w.motor.navigation.motion.controls << ','
                  << 1000 * physics::norm(now.velocity_m_s) << ','
                  << fields[tail::bank::ConstantTransportTime] * tail::bank::time_scale_s << ','
                  << curve.loss_s << ',' << curve.rate_rad_s * 180 / tail::pi << '\n';
    }
} catch(const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }

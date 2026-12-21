// Inter-substep clearance measurement. Inference only: frozen gait, motor 88
// and the installed chooser; no optimizer, no physics or guard change.
//
// The clearance certificate is evaluated only at the end of each 1.25 ms
// substep. Its envelope is a union of balls (11 mm head, 12 mm tail stations)
// and their convex hulls, so the envelope moves exactly as its ball centres
// move. The real body sits inside that envelope with a geometric slack s
// (head ellipsoid 10/6.4/8 mm inside 11 mm: s = 1 mm; tail section at most
// 1.5 mm rib + 4.85 mm half membrane inside 12 mm: s >= 5.65 mm). If every
// ball centre moves at most d during a substep and d <= s, the real body
// between two certified endpoints never leaves the certified envelope of the
// later endpoint. This tool measures d on the closest known bank approaches.
#define CUDARL_MATCHED_FORKS_NO_MAIN
#include "matched-bank-forks.cpp"

namespace {
struct Tracker {
    bool have = false;
    cudarl::physics::V head{}, spine[tail::stations + 1]{};
    double max_head_m = 0, max_tail_m = 0, min_gap_m = 1;
    double head_at_min_gap_m = 0, tail_at_min_gap_m = 0;
    uint64_t substeps = 0;
};

double distance(cudarl::physics::V a, cudarl::physics::V b) {
    const double dx = double(a.x) - b.x, dy = double(a.y) - b.y, dz = double(a.z) - b.z;
    return std::sqrt(dx*dx + dy*dy + dz*dz);
}

struct MeasuredClearance {
    Tracker* t;
    double operator()(const cudarl::pond_geometry_v1::Parameters& pond,
                      const cudarl::physics::BodyState& body, const tail::Snapshot& pose) const {
        const double gap = tail::motion_wet_gap_m(pond, body, pose);
        const auto head = body.position * cudarl::physics::scale;
        double dh = 0, dt = 0;
        if (t->have) {
            dh = distance(head, t->head);
            for (int i = 0; i <= tail::stations; ++i) dt = std::max(dt, distance(pose.spine_m[i], t->spine[i]));
            t->max_head_m = std::max(t->max_head_m, dh);
            t->max_tail_m = std::max(t->max_tail_m, dt);
            ++t->substeps;
        }
        if (gap < t->min_gap_m) { t->min_gap_m = gap; t->head_at_min_gap_m = dh; t->tail_at_min_gap_m = dt; }
        t->have = true; t->head = head;
        for (int i = 0; i <= tail::stations; ++i) t->spine[i] = pose.spine_m[i];
        return gap;
    }
};

void advance_measured(navchooser::World& w, const Models& m, Tracker& t) {
    while (!navchooser::ready(w) && !w.fault)
        navchooser::advance(w, m.gait.data(), m.packed_motor.data(), larger_pond, 4, false, MeasuredClearance{&t});
}
} // namespace

int main(int argc, char** argv) { try {
    require(argc == 7, "Expected GAIT MOTOR CHOOSER STARTS OUTPUT DEPTH");
    Models m; m.gait = tail::read_navigation_weights(argv[1], tail::NavigationMode::Gait);
    m.motor = steering::read_model(argv[2]); m.config.study = steering::Study::Rate; m.config.material = m.motor.material;
    m.packed_motor = m.motor.weights;
    m.packed_motor.insert(m.packed_motor.end(), m.motor.frozen_skip.begin(), m.motor.frozen_skip.end());
    m.policy = navchooser::read_weights(argv[3], &m.distant_feedback); m.starts = tail::read_navigation_worlds(argv[4]);
    require(m.distant_feedback == 2 && m.starts.size() == 12, "model mismatch");
    const fs::path out = fs::u8path(argv[5]); require(!fs::exists(out), "output exists"); fs::create_directories(out);
    const int depth = std::stoi(argv[6]);
    const auto head_geometry = cudarl::physics::body_geometry(0);
    const double head_slack = .011 - std::max({head_geometry.length * .5, double(head_geometry.half_height), double(head_geometry.half_width)});
    double tail_extent = 0;
    for (int i = 0; i < tail::stations; ++i) {
        const float s = (i + .5f) / tail::stations;
        tail_extent = std::max(tail_extent, double(tail::rib_radius(s) + .5f * tail::membrane_span(s)));
    }
    tail_extent = std::max(tail_extent, double(tail::rib_radius(0) + .5f * tail::membrane_span(0)));
    const double tail_slack = .012 - tail_extent;
    std::ofstream table(out / "episodes.csv");
    table << std::setprecision(12)
          << "fixture,simulated_s,fault,substeps,min_local_gap_mm,max_head_substep_um,max_tail_substep_um,"
             "head_substep_at_min_gap_um,tail_substep_at_min_gap_um,head_slack_um,tail_slack_um,pass\n";
    cudarl::nn::CpuMlp<float> actor(navchooser::actor_spec()); actor.params() = m.policy;
    uint64_t attempted = 0; int cases = 0, passes = 0;
    for (auto spec : {FixtureSpec{8, -1}, FixtureSpec{9, 1}}) for (int mirror = 0; mirror < 2; ++mirror) {
        const std::string name = "d" + std::to_string(depth) + "_phase" + std::to_string(spec.phase) + "_north_tangent_" +
            (spec.direction > 0 ? "east" : "west") + (mirror ? "_mirror_south" : "_original_north");
        const auto fixture = close_shore_fixture(m, spec.phase, 1, spec.direction, name.c_str());
        const auto& src = m.starts.at(spec.phase);
        navchooser::World w{};
        navchooser::initialize(w, src, horizontal_place(fixture, src), yaw_offset(fixture, src), m.motor.kind, m.config);
        if (mirror) reflect_initialized(w);
        Tracker t;
        advance_measured(w, m, t);
        while (!w.fault && w.motor.navigation.motion.controls < 6000) {
            require(navchooser::accept(w, pick(w, actor, m.distant_feedback)), "action rejected");
            advance_measured(w, m, t);
            require(w.attempted_substeps <= 96001, "episode substep cap exceeded");
        }
        require(!w.fault || w.fault == navchooser::Clearance, "unexpected fault");
        const bool pass = !w.fault && t.max_head_m <= head_slack && t.max_tail_m <= tail_slack;
        passes += pass;
        table << name << ',' << w.accepted_substeps / 800. << ',' << w.fault << ',' << t.substeps << ','
              << 1000 * t.min_gap_m << ',' << 1e6 * t.max_head_m << ',' << 1e6 * t.max_tail_m << ','
              << 1e6 * t.head_at_min_gap_m << ',' << 1e6 * t.tail_at_min_gap_m << ','
              << 1e6 * head_slack << ',' << 1e6 * tail_slack << ',' << pass << '\n';
        attempted += w.attempted_substeps; ++cases;
    }
    require(cases == 4, "wrong case count");
    std::ofstream manifest(out / "manifest.json");
    manifest << "{\"depth_mm\":" << depth << ",\"episodes\":" << cases << ",\"passes\":" << passes
             << ",\"horizon_s\":120,\"attempted_substeps\":" << attempted << ",\"optimizer_updates\":0,\"resets\":0}\n";
    std::cout << "depth " << depth << ": " << passes << "/" << cases << " inter-substep checks pass\n";
    return passes == cases ? 0 : 1;
} catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 2; } }

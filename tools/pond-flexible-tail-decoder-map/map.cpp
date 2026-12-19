// Reuse the fixed evaluator's exact deadband, interpolated minima and
// prominence metrics. This standalone executable has no trainer or GPU path.
#define main fixed_evaluator_entry_unused
#include "../pond-flexible-tail-steering/evaluate.cpp"
#undef main
#include "mirror_check.h"
#include <numeric>
#include <sstream>

namespace stall_map {
namespace steer = tail::steering;
constexpr int controls = 300, substeps = controls * tail::turn_substeps_per_control;
constexpr int half_second = 400;
static_assert(substeps == 4800 && fast::decision_controls == 4);
constexpr int batch_count = 12, batch_size = 88;
struct Spec {
    int id, phase, reflected, side, dose;
    bool even;
    std::string name;
    float trim() const { return dose / 20.f; }
};
Spec trial(int batch, int index) {
    // Pair original/mirror under each sign, with all eleven trim values.
    return {batch*batch_size + index, index/22, (index/11)%2, batch%2 ? 1 : -1, index%11-5,
            bool((batch/2)%2), std::array<std::string,3>{"motor88","parent29","split32"}[batch/4]};
}
fast::World initialize_world(const Spec& spec, const std::vector<tail::NavigationWorld>& starts) {
    const auto& source = starts.at(spec.phase*2);
    fast::World w{};
    fast::initialize(w, spec.reflected ? reflect_world(source) : source,
                     spec.side*30.f*radians_per_degree, fast::FeedbackMode::PhaseAware);
    if (w.fault) throw std::runtime_error("Invalid start");
    return w;
}
float radius(const physics::BodyState& body, float factor = 1.f) {
    const float yaw = body.angle[0], v = body.velocity[6] / (tail::gait_nominal_rate*factor);
    return sqrtf(yaw*yaw + v*v);
}
struct Heads {
    float means[3]{}, raw_amplitude, raw_frequency, amplitude, frequency, r, scaled;
    tail::BeatCourseSample feedback{};
};
Heads propulsion(const fast::World& w, const steer::Config& config,
                 const steer::Model& actor, bool even) {
    Heads h{};
    float x[tail::navigation_inputs]{};
    fast::observe_program(w,config,x);
    steer::mean(actor,x,h.means);
    h.raw_amplitude = h.means[1];
    h.raw_frequency = h.means[2];
    if (even) {
        // Reflect the observation at the same instant. No future trajectory,
        // velocity mutation, reinitialization or second policy.
        for (int j=0;j<=16;++j) if (j!=steer::RequestedSpeed) x[j] = -x[j];
        float reflected[3]{};
        steer::mean(actor,x,reflected);
        for (int j : {1,2}) h.means[j] = .5f*(h.means[j]+reflected[j]);
    }
    for (float value:h.means) if (!std::isfinite(value)) throw std::runtime_error("Invalid policy output");
    h.amplitude = expf(logf(2.f)*tanhf(h.means[1]));
    h.frequency = expf(logf(1.5f)*tanhf(h.means[2]));
    h.r = radius(w.navigation.motion.body);
    h.scaled = radius(w.navigation.motion.body,h.frequency);
    h.feedback = fast::whole_beat_sample(w);
    return h;
}
void inputs(const Spec& s, const fast::World& w, const Heads& h) {
    if (!(h.r > tail::gait_phase_floor_rad && h.scaled > tail::gait_phase_floor_rad &&
          h.feedback.fresh && horizontal_length(h.feedback.velocity_m_s) > .006 &&
          tail::motion_wet_gap_m(larger_pond,w.navigation.motion.body,w.pose) > 0 &&
          w.pose.tilt_deg <= fast::envelope_tilt_deg &&
          std::abs(w.navigation.motion.request.origin_m.y-w.pose.com_m.y) <= fast::envelope_depth_error_m))
        throw std::runtime_error("Invalid moving fixture "+std::to_string(s.id));
}
struct Trace {
    std::vector<Sample> samples;
    std::ostringstream decisions;
    int attempts=0, accepted=0, raw_near=0, scaled_near=0, fault=0;
    double first_raw=-1, first_scaled=-1, min_gap=1., max_depth=0., max_tilt=0.;
    void capture(const tail::TurnWorld& world, const tail::Snapshot& p) {
        const auto& b=world.body;
        const double t=samples.size()*substep_s;
        samples.push_back({t,p.com_m,b.angle[0],b.velocity[6],b.angle[2],b.velocity[8]});
        if (radius(b)<tail::gait_phase_floor_rad && raw_near++==0) first_raw=t;
    }
};
void diagnostic_decision(const Spec& s, fast::World& w, const steer::Model& model,
        const steer::Config& cfg, const std::vector<float>& gait, Trace& trace, int c) {
    auto h=propulsion(w,cfg,model,s.even);
    if (!c) inputs(s,w,h);
    const double time=c*control_s;
    if (h.scaled < tail::gait_phase_floor_rad && trace.scaled_near++==0) trace.first_scaled=time;
    const float original=h.means[0];
    // Substitute only the requested trim. Finite endpoint logits give tanhf=+/-1.
    // The actual slew, fitting, joint targets and actuators stay native.
    h.means[0]=std::abs(s.dose)==5 ? std::copysign(16.f,s.trim()) : atanhf(s.trim()/tail::yaw_offset_limit);
    const float requested=tail::yaw_offset_limit*tanhf(h.means[0]);
    if (std::abs(requested-s.trim())>1.e-7f || !steer::program_enabled(w.navigation,cfg))
        throw std::runtime_error("Trim substitution mismatch");
    const float prior=w.applied_offset;
    fast::decode_program(w,h.means,gait.data(),cfg);
    const float expected=prior+physics::clamp(requested-prior,-tail::yaw_offset_slew,tail::yaw_offset_slew);
    if (w.applied_offset!=expected || std::abs(w.applied_offset)>tail::yaw_offset_limit)
        throw std::runtime_error("Native applied offset mismatch");
    const auto& b=w.navigation.motion.body;
    trace.decisions<<s.id<<','<<c/4<<','<<time<<','<<original<<','<<requested<<','<<w.applied_offset
        <<','<<h.raw_amplitude<<','<<h.raw_frequency<<','<<h.means[1]<<','<<h.means[2]
        <<','<<h.amplitude<<','<<h.frequency<<','<<b.angle[0]<<','<<b.velocity[6]
        <<','<<b.angle[2]<<','<<b.velocity[8]<<','<<h.r<<','<<h.scaled
        <<','<<(h.scaled<tail::gait_phase_floor_rad)<<','<<w.targets[0]<<','<<w.targets[1]
        <<','<<h.feedback.period_s<<','<<h.feedback.period_measured<<','<<h.feedback.fresh
        <<','<<1000*horizontal_length(h.feedback.velocity_m_s)<<'\n';
}
Trace replay(const Spec& s, const std::vector<tail::NavigationWorld>& starts,
             const steer::Model& actor, const std::vector<float>& gait, Clock::time_point deadline) {
    auto world=initialize_world(s,starts);
    steer::Config cfg{}; cfg.study=actor.study;
    Trace tr; tr.samples.reserve(substeps+1); tr.decisions<<std::setprecision(10);
    auto& m=world.navigation.motion;
    tr.capture(m,world.pose);
    for (int c=0;c<controls;++c) {
        if (c%fast::decision_controls==0) {
            if (Clock::now()>deadline) throw std::runtime_error("Map deadline");
            diagnostic_decision(s,world,actor,cfg,gait,tr,c);
        }
        fast::prepare_program_request(world,cfg);
        int callback=0;
        const auto step=tail::step_turn_control(m,world.targets,larger_pond,[&](const tail::Snapshot& pose){
            fast::record_feedback_substep(world,pose);
            if (callback++) tr.capture(m,pose);
        },cfg.material);
        tr.attempts+=step.attempted_substeps; tr.accepted+=step.accepted_substeps;
        tr.min_gap=std::min(tr.min_gap,double(step.min_gap_m));
        tr.max_depth=std::max(tr.max_depth,double(step.max_depth_error_m));
        tr.max_tilt=std::max(tr.max_tilt,double(step.max_tilt_deg));
        tr.fault=step.fault;
        if (!tr.fault && (tr.max_tilt>fast::envelope_tilt_deg || tr.max_depth>fast::envelope_depth_error_m))
            tr.fault=fast::PoseEnvelope;
        if (tr.fault) break;
        if (callback!=17 || step.accepted_substeps!=16 || !(step.min_gap_m>0))
            throw std::runtime_error("Invalid native step accounting");
        world.pose=tail::snapshot(m.body);
        fast::record_feedback_control(world);
    }
    return tr;
}
struct Stats {
    double mean=0, low=0, high=0, share=0, speed=0, progress=0, change=0;
    std::vector<double> swings;
    int large=0, principal=0, inverted=0;
    double quantile(double fraction) const {
        if (swings.empty()) return 0;
        const auto x=(swings.size()-1)*fraction;
        const auto i=static_cast<size_t>(x);
        return swings[i]+(x-i)*(swings[static_cast<size_t>(std::ceil(x))]-swings[i]);
    }
    const char* label() const {
        if (quantile(.5)<.30) return "collapsed";
        return quantile(.5)>.60 && low<0 && high>0 ? "full" : "biased";
    }
    void write(std::ostream& os) const {
        os<<','<<mean<<','<<low<<','<<high<<','<<share<<','<<speed<<','<<progress<<',';
        number(os,change);
        os<<','<<swings.size()<<','<<large<<','<<principal<<','<<inverted<<',';
        if (!swings.empty()) os<<std::accumulate(swings.begin(),swings.end(),0.)/swings.size();
        for (double q:{0.,.25,.5,.75,1.}) {
            os<<',';
            if (!swings.empty()) os<<quantile(q);
        }
        os<<','<<quantile(.5);
    }
};
Stats summarize_trial(const Spec& spec, const Trace& tr, int from, V entry, V heading,
        const std::vector<Beat>& minima, const std::vector<Beat>& main, const std::vector<Beat>& flipped) {
    Stats a;
    const auto& samples=tr.samples;
    const double start=from*substep_s;
    a.low=1.e9; a.high=-1.e9;
    for (int j=from+1;j<=substeps;++j) {
        const double x=samples.at(j).root;
        a.mean+=x; a.low=std::min(a.low,x); a.high=std::max(a.high,x);
        a.share+=x*spec.side<0;
        if (j%half_second==0) a.speed+=horizontal_length(samples[j].com-samples[j-half_second].com);
    }
    const auto displacement=samples.back().com-samples[from].com;
    a.mean/=substeps-from; a.share/=substeps-from;
    a.speed*=1000/(6-start); a.progress=1000*physics::dot(displacement,heading)/(6-start);
    a.change=signed_angle(entry,displacement);
    const auto inside=[start](const Beat& b){return (b.begin+b.end)*.5 >= start;};
    for (const auto& b:minima) if (inside(b)) {
        a.swings.push_back(b.swing);
        if (b.swing>.6) ++a.large;
    }
    std::sort(a.swings.begin(),a.swings.end());
    a.principal=int(std::count_if(main.begin(),main.end(),inside));
    a.inverted=int(std::count_if(flipped.begin(),flipped.end(),inside));
    return a;
}
struct Report {
    std::ofstream cases,cycles,decisions;
    std::mutex lock;
    explicit Report(const fs::path& dir) {
        for (auto p:{&cases,&cycles,&decisions}) {
            p->exceptions(std::ios::failbit|std::ios::badbit);
            *p<<std::setprecision(12);
        }
        cases.open(dir/"cases.csv"); cycles.open(dir/"cycles.csv"); decisions.open(dir/"decisions.csv");
        cases<<"id,motor,mode,phase,reflected,side,trim_step,trim,attempted,accepted,fault,clearance_mm,"
               "tilt_deg,depth_error_mm,raw_near_samples,decoder_near_decisions,first_raw_near_s,first_decoder_near_s,near_rest";
        for (std::string prefix:{"all_","late_"})
            for (auto key:{"mean_root_rad","min_root_rad","max_root_rad","turn_side_share","speed_mm_s",
                          "projected_mm_s","course_change_deg","cycles","above_0p6","principal","inverted_principal",
                          "swing_mean","swing_min","swing_q25","swing_median","swing_q75","swing_max","score_rad"})
                cases<<','<<prefix<<key;
        cases<<",class\n";
        cycles<<"id,detector,begin_s,end_s,swing_rad,above_0p6,late\n";
        decisions<<"id,decision,time_s,original_trim_logit,requested_trim,applied_trim,raw_amp_logit,raw_phase_logit,"
            "used_amp_logit,used_phase_logit,amplitude_factor,frequency_factor,root_rad,root_rate,passive_rad,passive_rate,"
            "raw_radius,decoder_radius,decoder_near,yaw_target,pitch_target,feedback_period_s,period_measured,fresh,feedback_speed_mm_s\n";
    }
    void record(const Spec& s, const Trace& t, const std::vector<tail::NavigationWorld>& starts) {
        auto data=t.samples;
        const auto minima=complete_beats(data,true);
        const auto principal=main_complete_beats(data,true);
        const auto passive=complete_beats(data,false);
        const auto passive_main=main_complete_beats(data,false);
        for (auto& sample:data) {sample.root=-sample.root; sample.root_rate=-sample.root_rate;}
        const auto inverted=main_complete_beats(data,true);
        const auto maxima=complete_beats(data,true);
        const auto w=initialize_world(s,starts);
        std::lock_guard<std::mutex> guard(lock);
        decisions<<t.decisions.str()<<std::flush;
        const auto emit=[&](const std::vector<Beat>& beats,const char* kind) {
            for (const auto& b:beats)
                cycles<<s.id<<','<<kind<<','<<b.begin<<','<<b.end<<','<<b.swing<<','<<(b.swing>.60)<<','<<((b.begin+b.end)>=4.)<<'\n';
        };
        emit(minima,"minima"); emit(maxima,"maxima"); emit(principal,"principal"); emit(inverted,"inverted");
        emit(passive,"passive"); emit(passive_main,"passive_principal");
        cycles.flush();
        cases<<s.id<<','<<s.name<<','<<(s.even?"even":"native")<<','<<s.phase<<','<<s.reflected<<','
             <<(s.side>0?"left":"right")<<','<<s.dose<<','<<s.trim()<<','<<t.attempts<<','<<t.accepted<<','
             <<t.fault<<','<<1000*t.min_gap<<','<<t.max_tilt<<','<<1000*t.max_depth<<','<<t.raw_near<<','<<t.scaled_near<<',';
        if (t.first_raw>=0) cases<<t.first_raw;
        cases<<',';
        if (t.first_scaled>=0) cases<<t.first_scaled;
        cases<<','<<bool(t.raw_near||t.scaled_near);
        if (t.fault) cases<<std::string(36,',')<<",stopped\n";
        else {
            Stats stats;
            for (int from:{0,1600}) {
                stats=summarize_trial(s,t,from,w.navigation.motion.entry_course,w.navigation.motion.request.heading,
                                      minima,principal,inverted);
                stats.write(cases);
            }
            cases<<','<<stats.label()<<'\n';
        }
        cases.flush();
    }
};
using Models=std::array<steer::Model,3>;
void check_starts(const std::vector<tail::NavigationWorld>& starts, const Models& actors, const fs::path& out) {
    std::ofstream f(out/"starts.csv");
    f.exceptions(std::ios::failbit|std::ios::badbit);
    f<<"motor,mode,phase,reflected,side,raw_radius,decoder_radius,entry_mm_s\n"<<std::setprecision(10);
    for(int b=0;b<batch_count;++b) for(int i=0;i<batch_size;i+=11) {
        const auto spec=trial(b,i);
        const auto w=initialize_world(spec,starts);
        const auto& model=actors[b/4];
        steer::Config cfg{}; cfg.study=model.study;
        const auto h=propulsion(w,cfg,model,spec.even);
        f<<spec.name<<','<<(spec.even?"even":"native")<<','<<spec.phase<<','<<spec.reflected
         <<','<<spec.side<<','<<h.r<<','<<h.scaled<<','<<1000*horizontal_length(h.feedback.velocity_m_s)<<'\n';
        inputs(spec,w,h);
    }
}
void batch(int b,const std::vector<tail::NavigationWorld>& starts,const Models& models,
           const std::vector<float>& gait,const fs::path& out,Clock::time_point deadline) {
    Report report(out);
    std::atomic<int> next{0}, completed{0};
    std::atomic<bool> failed{false};
    std::mutex m;
    std::string error;
    std::vector<std::thread> threads;
    const auto n=std::clamp(std::thread::hardware_concurrency(),1u,12u);
    for(unsigned i=0;i<n;++i) threads.emplace_back([&] {
        while (!failed) {
            const int k=next++;
            if(k>=batch_size) return;
            const auto s=trial(b,k);
            try {
                auto t=replay(s,starts,models[b/4],gait,deadline);
                report.record(s,t,starts);
                ++completed;
                if(t.fault) throw std::runtime_error("Native stop "+std::to_string(t.fault));
            } catch(const std::exception& e) {
                std::lock_guard<std::mutex> g(m);
                if(!failed.exchange(true)) error="Trial "+std::to_string(s.id)+": "+e.what();
            }
        }
    });
    for(auto& thread:threads) thread.join();
    if(failed || completed!=batch_size) throw std::runtime_error("Batch incomplete: "+error);
}
} // namespace stall_map
int main(int argc,char** argv) try {
    using namespace stall_map;
    const auto deadline=Clock::now()+std::chrono::seconds(17);
    if (argc!=10 || std::string(argv[1])!="--decoder-stall-map-v1")
        throw std::runtime_error("Opt-in required. Run the guarded CPU study via run.ps1.");
    const auto starts=tail::read_navigation_worlds(argv[3]);
    const auto gait=tail::read_navigation_weights(argv[4],tail::NavigationMode::Gait);
    fast::validate_frozen_gait(gait);
    const Models actors{steer::read_model(argv[5]),steer::read_model(argv[6]),steer::read_model(argv[7])};
    if(starts.size()!=8 || actors[0].study!=steer::Study::RateResponse || actors[1].study!=steer::Study::SpeedError ||
       actors[2].study!=steer::Study::Split) throw std::runtime_error("Incorrect actor or fixture");
    for (const auto& m:actors) if(m.material!=tail::Material::Baseline) throw std::runtime_error("Wrong material");
    const fs::path dir=argv[9];
    const std::string mode=argv[2];
    if(!fs::create_directory(dir)) throw std::runtime_error("Will not overwrite a stage");
    if(mode=="twins") {
        check_starts(starts,actors,dir);
        verify_twins(starts,argv[8],dir,larger_pond);
    } else {
        const auto b=std::stoi(mode);
        if(b<0 || b>=batch_count || !fs::is_regular_file(dir.parent_path()/"twins"/"qualified"))
            throw std::runtime_error("Require qualified physics check and valid batch number");
        batch(b,starts,actors,gait,dir,deadline);
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}

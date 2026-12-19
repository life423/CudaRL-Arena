// Frozen diagnostics only. The live decoder and training policy never use this code.
#include "v1_scoring.h"

namespace stall_map {
constexpr double pi_d=3.14159265358979323846, omega=2.*pi_d;
constexpr double decision_s=control_s*fast::decision_controls;
constexpr int target_limit_fault=7;
static_assert(physics::limit==1.f && tail::gait_nominal_rate==2.f*tail::pi);

struct ClockedStroke {
    double k, psi=0;
    // Fitted unit-amplitude post-tanh waveform. The moving basis has no rest kick.
    static double waveform(double angle,const std::vector<float>& gait) {
        const auto basis=[](double x) {return std::tanh(std::tanh(tail::gait_seed_hidden_gain*x));};
        constexpr int base=fast::gait_readout+fast::phase_row;
        return std::tanh(gait[base]*basis(std::sin(angle))+gait[base+1]*basis(std::cos(angle)));
    }
    static double mix(double wave,double amp,double bias,double asym) {
        return bias+amp*wave+asym*std::abs(wave);
    }
    void act(const Spec& s,fast::World& w,const Heads& h,const std::vector<float>& gait,
             bool sweep,Trace& trace,std::ostream& log,int frame) {
        const auto& body=w.navigation.motion.body;
        const double time=frame*control_s;
        const double phi=(body.angle[0]!=0 || body.velocity[6]!=0)
            ? std::atan2(double(body.angle[0]),double(body.velocity[6])/omega) : psi;
        if (frame==0) psi=phi;
        if(h.scaled<tail::gait_phase_floor_rad && trace.scaled_near++==0) trace.first_scaled=time;
        // Same diagnostic substitution and slew as v1. Asymmetry is a separate
        // fixed input only in the conditional, zero-bias follow-up.
        const float requested=sweep?0.f:tail::yaw_offset_limit*tanhf(
            std::abs(s.dose)==5 ? std::copysign(16.f,s.trim()) : atanhf(s.trim()/tail::yaw_offset_limit));
        w.applied_offset+=physics::clamp(requested-w.applied_offset,-tail::yaw_offset_slew,tail::yaw_offset_slew);
        if(std::abs(w.applied_offset)>tail::yaw_offset_limit ||
           std::abs(requested-(sweep?0.f:s.trim()))>1e-7f)
            throw std::runtime_error("Trim contract");
        const double bias=w.applied_offset, asym=sweep?s.trim():0.;
        const double wave=waveform(psi,gait);
        const double desired=mix(wave,h.amplitude,bias,asym);
        const double rate=omega*h.frequency+k*std::sin(phi-psi);
        const double next=psi+decision_s*rate;
        // Reflect a command at fixed propulsion. This is distinct from the
        // physical mirror preflight and from querying an asymmetric actor.
        const double twin=mix(waveform(psi+pi_d,gait),h.amplitude,-bias,-asym);
        const double twin_rate=omega*h.frequency+k*std::sin((phi+pi_d)-(psi+pi_d));
        const double err=std::max(std::abs(desired+twin),std::abs(rate-twin_rate));
        if(!std::isfinite(desired) || !std::isfinite(next) || !std::isfinite(err) ||
           !(next>psi) || err>1e-6) throw std::runtime_error("Nonfinite phase or command parity failure");
        if(std::abs(desired)>physics::limit) trace.fault=target_limit_fault;
        // Failed commands are recorded but never applied, clipped or retried.
        if(!trace.fault) {
            w.targets[0]=static_cast<float>(desired);
            w.targets[1]=0.f;
        }
        log<<s.id<<','<<frame/4<<','<<k<<','<<psi<<','<<phi<<','<<rate<<','<<next<<','
           <<wave<<','<<bias<<','<<asym<<','<<desired<<','<<err<<','<<int(!trace.fault)<<'\n';
        trace.decisions<<s.id<<','<<frame/4<<','<<time<<','<<h.means[0]<<','<<requested<<','<<w.applied_offset
            <<','<<h.raw_amplitude<<','<<h.raw_frequency<<','<<h.means[1]<<','<<h.means[2]
            <<','<<h.amplitude<<','<<h.frequency<<','<<body.angle[0]<<','<<body.velocity[6]
            <<','<<body.angle[2]<<','<<body.velocity[8]<<','<<h.r<<','<<h.scaled
            <<','<<(h.scaled<tail::gait_phase_floor_rad)<<','<<desired<<",0,"<<h.feedback.period_s
            <<','<<h.feedback.period_measured<<','<<h.feedback.fresh<<','
            <<1000*horizontal_length(h.feedback.velocity_m_s)<<'\n';
        psi=next;
    }
};

Trace replay_oscillator(const Spec& s,const std::vector<tail::NavigationWorld>& starts,
             const steer::Model* actor,const std::vector<float>& gait,Clock::time_point deadline,
             double k,std::ostream& log) {
    auto world=initialize_world(s,starts);
    steer::Config cfg{}; cfg.study=actor?actor->study:steer::Study::RateResponse;
    Trace tr; tr.samples.reserve(substeps+1); tr.decisions<<std::setprecision(10);
    auto& m=world.navigation.motion;
    ClockedStroke oscillator{k};
    tr.capture(m,world.pose);
    tr.min_gap=tail::motion_wet_gap_m(larger_pond,m.body,world.pose);
    for(int c=0;c<controls;++c) {
        if(c%fast::decision_controls==0) {
            if(Clock::now()>deadline) throw std::runtime_error("Map deadline");
            Heads h{};
            if(actor) h=propulsion(world,cfg,*actor,s.even);
            else {
                h.amplitude=h.frequency=1.f;
                h.r=h.scaled=radius(m.body);
                h.feedback=fast::whole_beat_sample(world);
            }
            if(!c) inputs(s,world,h);
            oscillator.act(s,world,h,gait,!actor,tr,log,c);
            if(tr.fault) break;
        }
        fast::prepare_program_request(world,cfg);
        int callback=0;
        const auto step=tail::step_turn_control(m,world.targets,larger_pond,[&](const tail::Snapshot& pose){
            fast::record_feedback_substep(world,pose);
            if(callback++) tr.capture(m,pose);
        },cfg.material);
        tr.attempts+=step.attempted_substeps; tr.accepted+=step.accepted_substeps;
        tr.min_gap=std::min(tr.min_gap,double(step.min_gap_m));
        tr.max_depth=std::max(tr.max_depth,double(step.max_depth_error_m));
        tr.max_tilt=std::max(tr.max_tilt,double(step.max_tilt_deg));
        tr.fault=step.fault;
        if(!tr.fault && (tr.max_tilt>fast::envelope_tilt_deg || tr.max_depth>fast::envelope_depth_error_m))
            tr.fault=fast::PoseEnvelope;
        if(tr.fault) break;
        if(callback!=17 || step.accepted_substeps!=16 || !(step.min_gap_m>0))
            throw std::runtime_error("Invalid native step accounting");
        world.pose=tail::snapshot(m.body);
        fast::record_feedback_control(world);
    }
    return tr;
}

void batch_v3(int b,double k,const std::vector<tail::NavigationWorld>& starts,const Models& models,
              const std::vector<float>& gait,const fs::path& out,Clock::time_point deadline) {
    Report report(out);
    const bool sweep=b==batch_count;
    std::ofstream clocks(out/"oscillator.csv");
    clocks.exceptions(std::ios::failbit|std::ios::badbit);
    clocks<<"id,decision,k,psi,root_phase,psi_rate,next_psi,wave_rad,bias,asym,target_rad,mirror_error,applied\n";
    std::atomic<int> next{0}, completed{0};
    std::atomic<bool> failed{false};
    std::mutex guard;
    std::string error;
    std::vector<std::thread> threads;
    for(unsigned i=0;i<std::clamp(std::thread::hardware_concurrency(),1u,12u);++i)
        threads.emplace_back([&]{
            while(!failed) {
                const int j=next++;
                if(j>=batch_size) return;
                auto s=trial(sweep?0:b,j);
                if(sweep){
                    s.name="fixed_asym";
                    s.side=s.dose==0?(s.reflected?-1:1):(s.dose<0?1:-1);
                }
                try {
                    std::ostringstream log; log<<std::setprecision(17);
                    auto t=replay_oscillator(s,starts,sweep?nullptr:&models[b/4],gait,deadline,k,log);
                    report.record(s,t,starts);
                    {std::lock_guard<std::mutex> lock(guard);clocks<<log.str()<<std::flush;}
                    ++completed;
                    if(t.fault && t.fault!=target_limit_fault) throw std::runtime_error("Native stop "+std::to_string(t.fault));
                } catch(const std::exception& e){
                    std::lock_guard<std::mutex> lock(guard);
                    if(!failed.exchange(true))error="Trial "+std::to_string(s.id)+": "+e.what();
                }
            }
        });
    for(auto& worker:threads)worker.join();
    if(failed || completed!=batch_size) throw std::runtime_error("Incomplete batch: "+error);
}
} // namespace stall_map
int main(int argc,char** argv) try {
    using namespace stall_map;
    const auto deadline=Clock::now()+std::chrono::seconds(17);
    if(argc!=11 || std::string(argv[1])!="--decoder-stall-map-v3")
        throw std::runtime_error("Explicit v3 diagnostic flag required. Use v3/run.ps1.");
    const auto starts=tail::read_navigation_worlds(argv[3]);
    const auto gait=tail::read_navigation_weights(argv[4],tail::NavigationMode::Gait);
    fast::validate_frozen_gait(gait);
    const Models actors{steer::read_model(argv[5]),steer::read_model(argv[6]),steer::read_model(argv[7])};
    if(starts.size()!=8 || actors[0].study!=steer::Study::RateResponse || actors[1].study!=steer::Study::SpeedError ||
       actors[2].study!=steer::Study::Split) throw std::runtime_error("Incorrect actor or fixture");
    for(const auto& m:actors) if(m.material!=tail::Material::Baseline)throw std::runtime_error("Wrong material");
    const fs::path dir=argv[9];
    const std::string stage=argv[2], gain=argv[10];
    const double k=gain=="0"?0.:gain=="0.5"?.5:gain=="2"?2.:-1.;
    if(k<0)throw std::runtime_error("Undeclared gain");
    if(stage=="twins") {
        if(!fs::create_directory(dir))throw std::runtime_error("Existing twins");
        check_starts(starts,actors,dir);
        verify_twins(starts,argv[8],dir,larger_pond);
    } else {
        const int b=stage=="asym"?batch_count:std::stoi(stage);
        if(b<0 || b>batch_count || !fs::is_regular_file(dir.parent_path().parent_path()/"twins"/"qualified") ||
           (b==batch_count && !fs::is_regular_file(dir.parent_path()/"sweep-approved")))
            throw std::runtime_error("Missing diagnostic gate");
        if(!fs::create_directory(dir))throw std::runtime_error("Existing results");
        batch_v3(b,k,starts,actors,gait,dir,deadline);
    }
    return 0;
} catch(const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}

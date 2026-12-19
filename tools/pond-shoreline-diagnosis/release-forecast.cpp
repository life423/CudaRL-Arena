// A frozen counterfactual. Compare a sustained turn with a single chooser
// interval followed by zero rate at the same speed and retained heading.
#include "habitat_config.h"
#include "rl/flexible_tail_rate_chooser.h"
#include <array>
#include <filesystem>
#include <fstream>
#include <future>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

namespace t=cudarl::flexible_tail;
namespace rc=t::rate_chooser;
namespace mr=t::maneuver_room;
namespace ph=cudarl::physics;
namespace geo=cudarl::pond_geometry_v1;
using World=rc::World;
constexpr double cue=rc::decision_controls*double(t::motor_control_s),horizon=24.;
struct Path { ph::V end; double gap; };
struct Outcome { Path actual; double upper; int attempted,accepted,fault; };

// Reuse the archived motor fits, allowing no fitting to these unseen starts.
// Horizontal rotation carries the actual head and bent spine about the COM.
Path predict(const World& w,int action,bool pulse) {
    const auto now=t::fast::feedback_sample(w.motor),past=t::fast::feedback_sample(w.motor,25);
    auto velocity=now.velocity_m_s;velocity.y=0;
    const double speed=ph::norm(velocity);
    if(!now.reliable || speed<.003)throw std::runtime_error("missing qualified incoming course");
    const auto dir=velocity/float(speed);
    const double rate=past.reliable?t::yaw_offset_error(past.velocity_m_s,velocity)/.5:0.;
    const double error=t::yaw_offset_error(velocity,w.motor.navigation.motion.request.heading);
    const auto turn=mr::response(action); const auto release=mr::release(action/5);
    const double final_rate=turn.rate_deg_s*t::pi/180.,requested=rc::action_rate_deg_s(action)*t::pi/180.;
    const auto turn_angle=[&](double s){return final_rate*s+(rate-final_rate)*turn.rate_tau_s*(-std::expm1(-s/turn.rate_tau_s));};
    const bool straight=action%5==2;
    const double pivot=straight?0.:cue;
    const double angle0=straight?0.:turn_angle(cue);
    const double rate0=straight?rate:final_rate+(rate-final_rate)*std::exp(-cue/turn.rate_tau_s);
    const double remaining=std::remainder(error+requested*pivot-angle0,2.*geo::pi);
    const double correction=release.gain*remaining;
    const auto rotating_speed=[&](double s){return turn.speed_mm_s*.001+(speed-turn.speed_mm_s*.001)*std::exp(-s/turn.speed_tau_s);};
    const double speed0=straight?speed:rotating_speed(cue);
    const auto releasing=[&](double s){return straight || (pulse && s>=cue);};
    const auto angle=[&](double s){
        if(!releasing(s))return turn_angle(s);
        const double dt=s-pivot,decay=std::exp(-dt/release.course_tau_s);
        return angle0+correction*(1.-decay)+(rate0-correction/release.course_tau_s)*dt*decay;
    };
    const auto speed_at=[&](double s){
        if(!releasing(s))return rotating_speed(s);
        return release.speed_mm_s*.001+(speed0-release.speed_mm_s*.001)*std::exp(-(s-pivot)/release.speed_tau_s);
    };
    const auto origin=w.pose.com_m;
    Path out{origin,t::motion_wet_gap_m(larger_pond,w.motor.navigation.motion.body,w.pose,1.)};
    constexpr double dt=.2;
    auto body=w.motor.navigation.motion.body;
    auto pose=w.pose;
    for(int i=0;i<120;++i){
        const double s=(i+.5)*dt,mid=angle(s),ds=speed_at(s)*dt;
        out.end.x+=float(ds*(dir.x*std::cos(mid)+dir.z*std::sin(mid)));
        out.end.z+=float(ds*(dir.z*std::cos(mid)-dir.x*std::sin(mid)));
        const double yaw=angle((i+1)*dt),c=std::cos(yaw),sn=std::sin(yaw);
        const auto transform=[&](ph::V v){
            const auto d=v-origin;
            return ph::V{float(out.end.x+c*d.x+sn*d.z),v.y,float(out.end.z+c*d.z-sn*d.x)};
        };
        body.position=transform(w.motor.navigation.motion.body.position*ph::scale)/ph::scale;
        for(int j=0;j<=t::stations;++j)pose.spine_m[j]=transform(w.pose.spine_m[j]);
        out.gap=std::min(out.gap,t::motion_wet_gap_m(larger_pond,body,pose,1.));
    }
    return out;
}

Outcome measure(World w,int action,bool pulse,const std::vector<float>& gait,const std::vector<float>& motor){
    auto& body=w.motor.navigation.motion.body;
    Outcome o{{w.pose.com_m,1.},1.,0,0,0};
    const auto sample=[&](const t::Snapshot& pose){
        o.actual.end=pose.com_m;
        o.actual.gap=std::min(o.actual.gap,t::motion_wet_gap_m(larger_pond,body,pose,1.));
        const auto witness=[&](ph::V p){
            const auto q=geo::sample(larger_pond,p.x,p.z);
            if(!q.valid)throw std::runtime_error("invalid physical witness");
            o.upper=std::min(o.upper,std::min(p.y-q.height_m,-double(p.y))+2e-7);
        };
        witness(body.position*ph::scale+body.orientation.rotate({0,-ph::body_geometry(0).half_height,0}));
        for(const auto& pt:pose.spine_m)witness(pt);
    };
    sample(w.pose);
    for(int i=0;i<30&&!o.fault;++i){
        if(!rc::accept(w,pulse&&i>0?action/5*5+2:action))throw std::runtime_error("invalid fork boundary");
        for(int k=0;k<rc::decision_controls&&!o.fault;k+=4){
            float x[t::navigation_inputs],mean[3];
            t::fast::observe_program(w.motor,w.config,x);
            t::steering::infer(w.motor_kind,motor.data(),motor.data()+563,x,mean);
            const auto result=t::fast::advance_program(w.motor,mean,gait.data(),larger_pond,w.config,4,sample);
            o.attempted+=result.attempted_substeps;o.accepted+=result.accepted_substeps;o.fault=result.fault;
            if(o.fault)sample(t::snapshot(body));
        }
    }
    if(o.actual.gap>o.upper+2e-7 || (o.fault!=0 && o.fault!=rc::Clearance) ||
       o.attempted!=o.accepted+(o.fault?1:0) || (!o.fault && o.accepted!=19200))
        throw std::runtime_error("invalid physical continuation");
    return o;
}
int main(int argc,char**argv){try{
    if(argc<5 || std::filesystem::exists(argv[3]))throw std::runtime_error("GAIT MOTOR FRESH.csv WORLD.bin ...");
    const auto gait=t::read_navigation_weights(argv[1],t::NavigationMode::Gait);
    auto m=t::steering::read_model(argv[2]);auto motor=m.weights;
    motor.insert(motor.end(),m.frozen_skip.begin(),m.frozen_skip.end());
    std::ofstream file;file.exceptions(std::ios::badbit|std::ios::failbit);file.open(argv[3]);
    file<<std::setprecision(10)<<"state,action,continuation,attempted,accepted,guard,published_held_mm,local_held_mm,local_pulse_mm,observed_lower_mm,observed_upper_mm,held_endpoint_error_mm,pulse_endpoint_error_mm\n";
    for(int n=4;n<argc;++n){
        const auto bytes=cudarl::checkpoint::read(argv[n]);cudarl::checkpoint::Reader r{bytes};
        if(r.value<uint32_t>()!=1)throw std::runtime_error("snapshot schema");
        const auto w=r.value<World>();r.finish();
        const auto original=mr::forecast(w.motor,larger_pond);
        if(!rc::ready(w)||!original.valid || w.motor_kind!=t::steering::Kind::ProgramNonlinear)
            throw std::runtime_error(std::string("invalid decision ")+argv[n]);
        std::array<std::future<std::array<Outcome,2>>,15> futures;
        for(int a=0;a<15;++a)futures[a]=std::async(std::launch::async,[&,a]{
            auto held=measure(w,a,false,gait,motor);
            return std::array<Outcome,2>{held,a%5==2?held:measure(w,a,true,gait,motor)};
        });
        for(int a=0;a<15;++a){
            const auto outcomes=futures[a].get();
            const auto held=predict(w,a,false),pulse=predict(w,a,true);
            for(int j=0;j<2;++j){
                const auto& o=outcomes[j];
                const auto err=[&](const Path& p){return 1000.*std::hypot(p.end.x-o.actual.end.x,p.end.z-o.actual.end.z);};
                file<<std::filesystem::path(argv[n]).generic_string()<<','<<a<<','<<(j?"pulse":"held")<<','<<o.attempted<<','<<o.accepted<<','<<o.fault<<','
                    <<1000*original.minimum_gap_m[a]<<','<<1000*held.gap<<','<<1000*pulse.gap<<','<<1000*o.actual.gap<<','<<1000*o.upper<<',';
                if(!o.fault)file<<err(held);
                file<<',';if(!o.fault)file<<err(pulse);file<<'\n';
            }
        }
    }
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 2;}}

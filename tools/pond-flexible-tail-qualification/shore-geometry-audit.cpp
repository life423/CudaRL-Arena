// Independent vertical clearance bounds on archived native poses. The optional
// held-action mode observes every native substep until the existing guard or 24 s.
#include "habitat_config.h"
#include "rl/flexible_tail_rate_chooser.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <future>
#include <iomanip>
#include <iostream>
#include <queue>
#include <stdexcept>
#include <string>
#include <vector>

namespace tail = cudarl::flexible_tail;
namespace phys = cudarl::physics;
namespace pond = cudarl::pond_geometry_v1;
namespace fs = std::filesystem;
using World = tail::rate_chooser::World;
constexpr double pi = pond::pi, tolerance = .00008, arithmetic_pad = .0000002;

struct Vec {
    double x, y, z;
    Vec operator+(Vec b) const {return {x+b.x,y+b.y,z+b.z};}
    Vec operator-(Vec b) const {return {x-b.x,y-b.y,z-b.z};}
    Vec operator*(double s) const {return {s*x,s*y,s*z};}
};
Vec v(phys::V a) {return {a.x,a.y,a.z};}
double norm(Vec a) {return std::hypot(a.x,a.y,a.z);}
Vec cross(Vec a,Vec b) {return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};}

double gap(Vec a) {
    const auto q=pond::sample(larger_pond,a.x,a.z);
    if(!q.valid || q.shoreline_coordinate>=1.) throw std::runtime_error("outside wet geometry");
    return std::min(a.y-q.height_m,-a.y);
}

// t=(rho-F(theta))/(S(theta)-F(theta)), where F is the flat ellipse and S
// the harmonic shoreline. On the slope, rho >= min(F). max(smoothstep')=15/8.
double terrain_lipschitz() {
    const auto& p=larger_pond;
    const double ax=p.water_radius_x_m/p.flat_radius_x_m, az=p.water_radius_z_m/p.flat_radius_z_m;
    const double fmin=1/std::max(ax,az), fmax=1/std::min(ax,az);
    const double df=.5*std::abs(ax*ax-az*az)/std::pow(std::min(ax,az),3);
    const double ds=.022*3+.014*5+.009*7;
    return std::abs(p.floor_y_m)*1.875*(1+std::max(df,ds)/fmin)/
           (std::min(p.water_radius_x_m,p.water_radius_z_m)*(.955-fmax));
}
enum class Form {Ellipsoid,Barrel,Rectangle};
struct Surface {
    Form kind;
    Vec center, a, b, c;
    double du,dv;  // upper bounds on each parametric derivative norm
    int link;     // head 0, tail 1..6
    Vec at(double u,double w) const {
        if(kind==Form::Ellipsoid)
            return center + a*(std::cos(u)*std::cos(w)) + b*std::sin(u) + c*(std::cos(u)*std::sin(w));
        if(kind==Form::Barrel)return center+a*u+b*std::cos(w)+c*std::sin(w);
        return center+a*u+b*w;
    }
};
Surface ellipsoid(Vec center,Vec x,Vec y,Vec z,int link) {
    // Frobenius norm upper-bounds spectral norm, including floating quaternion drift.
    const double maximum=std::hypot(norm(x),norm(y),norm(z));
    return {Form::Ellipsoid,center,x,y,z,maximum,maximum,link};
}
void box(std::vector<Surface>& surfaces,Vec center,Vec x,Vec y,Vec z,int link) {
    const std::array<Vec,3> axes{x,y,z};
    for(int i=0;i<3;++i) for(int sign:{-1,1}){
        const auto a=axes[(i+1)%3],b=axes[(i+2)%3];
        surfaces.push_back({Form::Rectangle,center+axes[i]*sign,a,b,{},norm(a),norm(b),link});
    }
}
struct Patch {
    int surface;
    double u,w,hu,hw,lower;
    bool operator<(const Patch& other)const{return lower>other.lower;}
};
struct Interval {double lo,hi;int link;size_t samples;};
Interval certify(const std::vector<Surface>& surfaces,double requested_tolerance=tolerance) {
    const double lipschitz=std::hypot(1.,terrain_lipschitz());
    std::priority_queue<Patch> pending;
    double best=1.;int witness=-1;size_t samples=0;
    const auto push=[&](int i,double u,double w,double hu,double hw) {
        const auto& s=surfaces[i];
        const auto point=s.at(u,w);
        const double value=gap(point);
        ++samples;
        if(value<best){best=value;witness=s.link;}
        const double lo=value-lipschitz*(s.du*hu+s.dv*hw)-arithmetic_pad;
        if(lo<=best)pending.push({i,u,w,hu,hw,lo});
    };
    for(int i=0;i<int(surfaces.size());++i){
        const auto& s=surfaces[i];
        // Certify all patches remain inside the wet domain where the analytic
        // slope bound holds, independently of the sampled points.
        const double radial=std::hypot(s.center.x/larger_pond.water_radius_x_m,s.center.z/larger_pond.water_radius_z_m);
        if(radial+(norm(s.a)+norm(s.b)+norm(s.c))/std::min(larger_pond.water_radius_x_m,larger_pond.water_radius_z_m)>=.955)
            throw std::runtime_error("wet-domain bound unavailable for this geometry");
        push(i,0,0,s.kind==Form::Ellipsoid?pi/2:1.,s.kind==Form::Rectangle?1.:pi);
    }
    while(!pending.empty() && best+arithmetic_pad-pending.top().lower>requested_tolerance){
        if(samples>2000000)throw std::runtime_error("surface subdivision cap");
        const auto p=pending.top();pending.pop();
        const auto& s=surfaces[p.surface];
        if(s.du*p.hu>s.dv*p.hw){
            for(int sign:{-1,1})push(p.surface,p.u+sign*p.hu/2,p.w,p.hu/2,p.hw);
        }else{
            for(int sign:{-1,1})push(p.surface,p.u,p.w+sign*p.hw/2,p.hu,p.hw/2);
        }
    }
    return {pending.empty()?best-arithmetic_pad:std::min(best-arithmetic_pad,pending.top().lower),
            best+arithmetic_pad,witness,samples};
}

struct ShapeIntervals { Interval capsules, native_boxes; double solid_witness; int witness_link; };
// Candidate narrow-phase *diagnostic*. Bound each capsule in normalized pond
// coordinates. The angular extent of a disk of radius r seen at distance d>r
// is asin(r/d). The harmonic outline is 0.199-Lipschitz in its angle.
double segmented_certificate(const phys::BodyState& body,const tail::Snapshot& pose,bool local_outline) {
    const auto& p=larger_pond;
    const double inner=std::min(p.flat_radius_x_m/p.water_radius_x_m,p.flat_radius_z_m/p.water_radius_z_m);
    double minimum=1;
    const auto section=[&](Vec a,Vec b,double radius){
        const double ax=a.x/p.water_radius_x_m,az=a.z/p.water_radius_z_m;
        const double bx=b.x/p.water_radius_x_m,bz=b.z/p.water_radius_z_m;
        const double mid_x=(ax+bx)*.5,mid_z=(az+bz)*.5;
        const double small_radius=radius/std::min(p.water_radius_x_m,p.water_radius_z_m);
        const double disk=small_radius+std::hypot(bx-ax,bz-az)*.5, d=std::hypot(mid_x,mid_z);
        double shoreline=.955;
        if(local_outline && d>disk) shoreline=std::max(shoreline,
            pond::edge(std::atan2(mid_z,mid_x))-.199*std::asin(disk/d));
        const double far=std::max(std::hypot(ax,az),std::hypot(bx,bz))+small_radius;
        if(far>=shoreline){minimum=-1.;return;}
        const double t=std::max(0.,(far-inner)/(shoreline-inner));
        const double highest_bed=p.floor_y_m*(1-t*t*t*(t*(t*6-15)+10));
        minimum=std::min({minimum,std::min(a.y,b.y)-radius-highest_bed,-std::max(a.y,b.y)-radius});
    };
    const auto head=v(body.position*phys::scale);section(head,head,.011);
    for(int i=0;i<tail::stations;++i)section(v(pose.spine_m[i]),v(pose.spine_m[i+1]),.012);
    return minimum-1.e-6;
}

ShapeIntervals geometry(const phys::BodyState& body,double capsule_tolerance=tolerance) {
    tail::Geometry geom{};tail::shape(body,geom);
    std::vector<Surface> caps, model;
    const auto head=geom.body[0];const auto g=phys::body_geometry(0);
    const auto col=[&](phys::Q q,phys::V axis){return v(q.rotate(axis));};
    auto sph=[](Vec c,double r,int link){return ellipsoid(c,{r,0,0},{0,r,0},{0,0,r},link);};
    caps.push_back(sph(v(head.center),.011,0));
    const auto head_form=ellipsoid(v(head.center),col(head.q,{g.length/2,0,0}),col(head.q,{0,g.half_height,0}),
                                   col(head.q,{0,0,g.half_width}),0);
    model.push_back(head_form);
    // A sampled actual head-surface point supplies a valid upper bound on
    // the body's minimum; the tail centerline and rib also supply witnesses.
    double solid_witness=certify({head_form}).hi;int witness_link=0;
    for(int i=0;i<tail::stations;++i){
        const auto& l=geom.body[i+1];
        const auto a=v(geom.spine[i]),b=v(geom.spine[i+1]),mid=(a+b)*.5,half=(b-a)*.5;
        const auto axis=half*(1./norm(half));const Vec first=std::abs(axis.y)<.9?Vec{0,1,0}:Vec{0,0,1};
        const auto raw=cross(first,axis);const auto y=raw*(.012/norm(raw)),z=cross(axis,y);
        caps.push_back({Form::Barrel,mid,half,y,z,norm(half),std::hypot(norm(y),norm(z)),i+1});
        caps.push_back(sph(a,.012,i+1));
        if(i==tail::stations-1)caps.push_back(sph(b,.012,i+1));
        // Bound both the piecewise-midstation model and a monotone taper
        // along each span using its largest (proximal) rib and membrane.
        const auto t=float(i)/tail::stations;
        const auto h=tail::rib_radius(t)+.5f*tail::membrane_span(t);
        box(model,mid,half,col(l.q,{0,h,0}),col(l.q,{0,0,tail::rib_radius(t)}),i+1);
        for(int j=0;j<64;++j){
            const double angle=2*pi*j/64;
            const auto r=tail::rib_radius((float(i)+.5f)/tail::stations);
            const auto sample=mid+col(l.q,{0,float(r*std::cos(angle)),float(r*std::sin(angle))});
            const double candidate=gap(sample)+arithmetic_pad;
            if(candidate<solid_witness){solid_witness=candidate;witness_link=i+1;}
        }
    }
    return {certify(caps,capsule_tolerance),certify(model),solid_witness,witness_link};
}

struct OverlapControl {double shift, head_gap, fast_gap, local_gap;};
OverlapControl synthetic_overlap(phys::BodyState body) {
    const auto offset=body.orientation.rotate({0,-phys::body_geometry(0).half_height,0});
    const auto p=v(body.position*phys::scale+offset);
    const double rho=std::hypot(p.x/larger_pond.water_radius_x_m,p.z/larger_pond.water_radius_z_m);
    if(!(rho>0 && gap(p)>0))throw std::runtime_error("no clear head witness at replayed stop");
    const Vec radial{p.x/rho,0,p.z/rho};
    const auto direction=std::atan2(p.z/larger_pond.water_radius_z_m,p.x/larger_pond.water_radius_x_m);
    double lo=0,hi=pond::edge(direction)*.999-rho;
    if(!(hi>0 && gap(p+radial*hi)<-.001))throw std::runtime_error("no submerged overlap bracket");
    for(int i=0;i<45;++i){
        const double mid=(lo+hi)/2;
        if(gap(p+radial*mid)>-.001)lo=mid;else hi=mid;
    }
    const auto delta=radial*hi;
    body.position+=phys::V{float(delta.x/phys::scale),0,float(delta.z/phys::scale)};
    const double real_gap=gap(v(body.position*phys::scale+offset));
    const auto pose=tail::snapshot(body);
    const auto fast=tail::submerged_gap_m(larger_pond,body,pose);
    const auto local=segmented_certificate(body,pose,true);
    if(!(std::abs(real_gap+.001)<.000001 && fast<0 && local<=real_gap+arithmetic_pad))
        throw std::runtime_error("known local slope overlap was not rejected");
    return {norm(delta),real_gap,fast,local};
}

struct HeldResult {
    uint64_t accepted=0,attempted=0;
    int fault=0;
    double native=1,local=1,witness=1;
    double prediction=0,optimistic=0;
};
HeldResult held_clearance(World w,int action,const std::vector<float>& gait,const std::vector<float>& motor) {
    namespace chooser=tail::rate_chooser;
    const auto prediction=tail::maneuver_room::forecast(w.motor,larger_pond);
    HeldResult r;
    r.prediction=prediction.valid ? prediction.minimum_gap_m[action] : std::numeric_limits<double>::quiet_NaN();
    r.optimistic=prediction.valid ? prediction.optimistic_gap_m[action] : std::numeric_limits<double>::quiet_NaN();
    const auto& body=w.motor.navigation.motion.body;
    const auto observed=[&](const tail::Snapshot& pose){
        r.native=std::min(r.native,tail::submerged_gap_m(larger_pond,body,pose));
        r.local=std::min(r.local,segmented_certificate(body,pose,true));
        // Any one actual head or rib-centerline point suffices to bound the
        // true minimum from above. Observe the whole proxy for the lower bound.
        const auto bottom=body.position*phys::scale+body.orientation.rotate({0,-phys::body_geometry(0).half_height,0});
        r.witness=std::min(r.witness,gap(v(bottom))+arithmetic_pad);
        for(const auto& p:pose.spine_m)r.witness=std::min(r.witness,gap(v(p))+arithmetic_pad);
    };
    for(int decision=0;decision<30 && !r.fault;++decision){
        if(!chooser::accept(w,action))throw std::runtime_error("not an identical ready decision");
        for(int tick=0;tick<chooser::decision_controls && !r.fault;tick+=4){
            float x[tail::navigation_inputs],mean[3];
            tail::fast::observe_program(w.motor,w.config,x);
            if(w.motor_kind!=tail::steering::Kind::ProgramNonlinear)throw std::runtime_error("unexpected frozen motor");
            tail::steering::infer(w.motor_kind,motor.data(),motor.data()+563,x,mean);
            const auto step=tail::fast::advance_program(w.motor,mean,gait.data(),larger_pond,w.config,4,observed);
            r.accepted+=step.accepted_substeps;r.attempted+=step.attempted_substeps;r.fault=step.fault;
            w.pose=w.motor.pose;
            if(step.fault){if(step.fault!=chooser::Clearance)throw std::runtime_error("unexpected native stop");observed(tail::snapshot(body));}
        }
    }
    if((r.fault!=0)!=(r.native<=0)||r.witness<r.local-arithmetic_pad)throw std::runtime_error("invalid held path bound");
    return r;
}
int held_controls(int argc,char** argv) {
    if(argc<6)throw std::runtime_error("--held GAIT MOTOR OUT.csv DECISION-WORLD.bin ...");
    const auto gait=tail::read_navigation_weights(argv[2],tail::NavigationMode::Gait);
    auto m=tail::steering::read_model(argv[3]);auto motor=m.weights;
    motor.insert(motor.end(),m.frozen_skip.begin(),m.frozen_skip.end());
    std::ofstream out;out.exceptions(std::ios::failbit|std::ios::badbit);out.open(argv[4]);
    out<<std::setprecision(12)<<"state,action,forecast_mm,optimistic_forecast_mm,accepted_substeps,attempted_substeps,guard,censored,observed_native_min_mm,observed_physical_min_lower_mm,observed_physical_min_witness_upper_mm\n";
    for(int k=5;k<argc;++k){
        const auto bytes=cudarl::checkpoint::read(argv[k]);cudarl::checkpoint::Reader reader{bytes};
        if(reader.value<uint32_t>()!=1)throw std::runtime_error("unknown fork schema");
        const auto world=reader.value<World>();reader.finish();
        std::array<std::future<HeldResult>,15> forks;
        for(int a=0;a<15;++a) forks[a]=std::async(std::launch::async,[&,a]{return held_clearance(world,a,gait,motor);});
        for(int a=0;a<15;++a){
            const auto z=forks[a].get();
            out<<fs::path(argv[k]).generic_string()<<','<<a<<','<<1000*z.prediction<<','<<1000*z.optimistic<<','
               <<z.accepted<<','<<z.attempted<<','<<z.fault<<','<<(z.fault!=0)<<','<<1000*z.native<<','
               <<1000*z.local<<','<<1000*z.witness<<'\n';
        }
    }
    return 0;
}

int main(int argc,char** argv) {
    try {
        if(argc>1 && std::string(argv[1])=="--held")return held_controls(argc,argv);
        if(argc>3 && std::string(argv[1])=="--capsules"){
            if(fs::exists(argv[2]))throw std::runtime_error("require fresh capsule evidence");
            std::ofstream out;out.exceptions(std::ios::failbit|std::ios::badbit);out.open(argv[2]);
            out<<"state,capsule_lower_mm,capsule_upper_mm,samples,link\n"<<std::setprecision(12);
            for(int n=3;n<argc;++n){
                const auto bytes=cudarl::checkpoint::read(argv[n]);cudarl::checkpoint::Reader reader{bytes};
                if(reader.value<uint32_t>()!=1)throw std::runtime_error("unknown snapshot schema");
                const auto w=reader.value<World>();reader.finish();
                if(w.fault!=tail::rate_chooser::Clearance)throw std::runtime_error("expected stopped world");
                const auto c=geometry(w.motor.navigation.motion.body,.000005).capsules;
                out<<fs::path(argv[n]).generic_string()<<','<<1000*c.lo<<','<<1000*c.hi<<','<<c.samples<<','<<c.link<<'\n';
            }
            return 0;
        }
        if(argc==2 && std::string(argv[1])=="--self-test"){
            // Flat floor and free surface give analytic extrema for these bodies.
            const auto tests=std::array<Surface,5>{{
                ellipsoid({0,-.06,0},{.01,0,0},{0,.006,0},{0,0,.008},0),
                {Form::Rectangle,{0,-.12,0},{.012,0,0},{0,.004,.001},{},.012,std::hypot(.004,.001),1},
                {Form::Barrel,{0,-.13,0},{.01,0,0},{0,.005,0},{0,0,.005},.01,.0071,1},
                ellipsoid({0,-.179,0},{.005,0,0},{0,.005,0},{0,0,.005},0),
                ellipsoid({0,-.001,0},{.005,0,0},{0,.005,0},{0,0,.005},0)
            }};
            const double expected[]{.054,.056,.045,-.004,-.004};
            for(int i=0;i<int(tests.size());++i){const auto x=certify({tests[i]});if(!(x.lo<=expected[i] && x.hi>=expected[i] && x.hi-x.lo<=tolerance))throw std::runtime_error("analytic bound failure");}
            std::cout<<"Passed 5 analytic surface/bed checks, including overlap.\n";return 0;
        }
        if(argc<3)throw std::runtime_error("shore_geometry_audit OUT.csv STOP-WORLD.bin ...");
        std::ofstream out;out.exceptions(std::ios::failbit|std::ios::badbit);out.open(argv[1]);
        out<<"state,attempted_substeps,accepted_substeps,native_gap_mm,cached_pose_mixed_gap_mm,segmented_global_lo_mm,segmented_local_lo_mm,capsule_local_lo_mm,capsule_local_hi_mm,capsule_witness_link,model_enclosure_lo_mm,model_enclosure_hi_mm,model_enclosure_witness_link,physical_witness_hi_mm,physical_witness_link,local_edge,terrain_lipschitz,capsule_samples,model_samples,synthetic_outward_translation_mm,synthetic_head_overlap_gap_mm,synthetic_guard_mm,synthetic_segmented_local_lo_mm\n"<<std::setprecision(12);
        for(int n=2;n<argc;++n){
            const auto bytes=cudarl::checkpoint::read(argv[n]);cudarl::checkpoint::Reader reader{bytes};
            if(reader.value<uint32_t>()!=1)throw std::runtime_error("unknown world version");
            const auto world=reader.value<World>();reader.finish();
            const auto& body=world.motor.navigation.motion.body;
            const auto pose=tail::snapshot(body);
            const auto native=tail::submerged_gap_m(larger_pond,body,pose);
            if(world.fault!=tail::rate_chooser::Clearance || native>0 || world.attempted_substeps!=1+world.accepted_substeps)
                throw std::runtime_error("expected a genuine native rejection at "+std::string(argv[n]));
            const auto result=geometry(body);
            const auto overlap=synthetic_overlap(body);
            const double segmented=segmented_certificate(body,pose,false), localized=segmented_certificate(body,pose,true);
            const double local=pond::edge(std::atan2(pose.com_m.z/larger_pond.water_radius_z_m,pose.com_m.x/larger_pond.water_radius_x_m));
            const auto& a=result.capsules;const auto& m=result.native_boxes;
            if(result.solid_witness<m.lo || a.hi<a.lo || m.hi<m.lo || localized>a.hi || segmented>localized+arithmetic_pad)
                throw std::runtime_error("inconsistent brackets");
            out<<fs::path(argv[n]).generic_string()<<','<<world.attempted_substeps<<','<<world.accepted_substeps<<','<<1000*native<<','
               <<1000*tail::submerged_gap_m(larger_pond,body,world.pose)<<','<<1000*segmented<<','<<1000*localized<<','
               <<1000*a.lo<<','<<1000*a.hi<<','<<a.link<<','
               <<1000*m.lo<<','<<1000*m.hi<<','<<m.link<<','<<1000*result.solid_witness<<','<<result.witness_link<<','
               <<local<<','<<terrain_lipschitz()<<','<<a.samples<<','<<m.samples<<','<<1000*overlap.shift<<','
               <<1000*overlap.head_gap<<','<<1000*overlap.fast_gap<<','<<1000*overlap.local_gap<<'\n';
        }
    } catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}

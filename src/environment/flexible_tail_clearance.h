#pragma once

#include "environment/pond_geometry_v1.h"
#include "physics/flexible_tail.h"

namespace cudarl::flexible_tail {

#if defined(CUDARL_CLEARANCE_COUNTS) && defined(__CUDACC__)
// Frozen-collector instrumentation. Each lane is owned by one thread per
// launch. Separate substeps (band=0) from metric, forecast and start queries.
struct ClearanceCounts {
    unsigned long long queries, refined, footprints, proofs, visits, exhausted;
};
static __device__ ClearanceCounts query_counts[2][1024];
#endif

// A certified vertical gap for the fully submerged, contact-free model.
// Each segment's capsule is enclosed by the convex hull of its end balls.
// The head ellipsoid fits inside an 11 mm ball, and the tapered tail's
// cross sections fit inside 12 mm balls. No force or state change is applied.
CUDARL_HD inline double submerged_gap_m(const pond_geometry_v1::Parameters& pond,
                                        const physics::BodyState& body,
                                        const Snapshot& pose, double query_margin_m = 0.) {
    if (!pond_geometry_v1::valid_parameters(pond)) return -1;
    constexpr double min_shore_radius = 1 - .022 - .014 - .009;
    const double min_flat_radius = fmin(pond.flat_radius_x_m / pond.water_radius_x_m,
                                        pond.flat_radius_z_m / pond.water_radius_z_m);
    const double min_axis = fmin(pond.water_radius_x_m, pond.water_radius_z_m);
    double far_radius = 0, lowest_y = 1, highest_y = -1;
    const auto include_ball = [&](physics::V center, double radius) {
        const double x = center.x / pond.water_radius_x_m;
        const double z = center.z / pond.water_radius_z_m;
        far_radius = fmax(far_radius, sqrt(x*x + z*z) + radius/min_axis);
        lowest_y = fmin(lowest_y, center.y - radius);
        highest_y = fmax(highest_y, center.y + radius);
    };
    include_ball(body.position * physics::scale, .011 + query_margin_m);
    for (const auto& point : pose.spine_m) include_ball(point, .012 + query_margin_m);
    if (far_radius >= min_shore_radius) return -1;
    // Within the shore the slope coordinate increases with radial distance,
    // and decreases with both the flat-bed radius and shoreline radius.
    // Therefore these minimum radii bound bed height above the whole body.
    const double t = fmax(0., (far_radius - min_flat_radius) / (min_shore_radius - min_flat_radius));
    const double rise = t*t*t*(t*(t*6 - 15) + 10);
    const double bed_upper = pond.floor_y_m * (1 - rise);
    return fmin(lowest_y - bed_upper, -highest_y) - 1e-6;
}

// Distance in the horizontal plane is measured in normalized pond coordinates.
// The projected capsule lies in a disk about its midpoint. The edge harmonic's
// derivative is bounded by .022*3 + .014*5 + .009*7 over the disk's angular span.
CUDARL_HD inline double capsule_wet_gap(const pond_geometry_v1::Parameters& pond,
    physics::V a, physics::V b, double radius, double min_axis, double min_flat) {
    const double ax=a.x/pond.water_radius_x_m, az=a.z/pond.water_radius_z_m;
    const double bx=b.x/pond.water_radius_x_m, bz=b.z/pond.water_radius_z_m;
    const double mx=.5*(ax+bx), mz=.5*(az+bz), distance=hypot(mx,mz);
    const double cap=radius/min_axis, disk=cap+.5*hypot(bx-ax,bz-az);
    constexpr double global_rim=1.-.022-.014-.009, slope_bound=.022*3+.014*5+.009*7;
    double rim=global_rim;
    if (distance>disk) {
        rim=fmax(rim,pond_geometry_v1::edge(atan2(mz,mx))-slope_bound*asin(disk/distance));
    }
    const double far=fmax(hypot(ax,az),hypot(bx,bz))+cap;
    if (far>=rim) return -1.;
    const double t=fmax(0.,(far-min_flat)/(rim-min_flat));
    const double bed=pond.floor_y_m*(1.-t*t*t*(t*(t*6.-15.)+10.));
    return fmin(fmin(double(a.y),double(b.y))-radius-bed,
                -fmax(double(a.y),double(b.y))-radius)-1e-6;
}

// Bound the local native bed above a square. Its maximum normalized radius
// occurs at a corner. The rim and inner ellipse have bounded angular slopes.
CUDARL_HD inline double rectangle_bed_upper(const pond_geometry_v1::Parameters& p,
        double x,double z,double half_x,double half_z) {
    const double nx=x/p.water_radius_x_m,nz=z/p.water_radius_z_m;
    const double hx=half_x/p.water_radius_x_m,hz=half_z/p.water_radius_z_m;
    const double radial=hypot(nx,nz),disk=hypot(hx,hz);
    const double ax=p.water_radius_x_m/p.flat_radius_x_m,az=p.water_radius_z_m/p.flat_radius_z_m;
    double flat=1./fmax(ax,az),rim=.955;
    if(radial>disk) {
        const double span=asin(disk/radial),minor=fmin(ax,az);
        const double df=.5*fabs(ax*ax-az*az)/(minor*minor*minor);
        flat=fmax(flat,radial/hypot(nx*ax,nz*az)-df*span);
        rim=fmax(rim,pond_geometry_v1::edge(atan2(nz,nx))-.199*span);
    }
    const double far=hypot(fabs(nx)+hx,fabs(nz)+hz);
    if(far>=rim)return 1.; // Outside the certified wet sector.
    const double u=fmax(0.,(far-flat)/(rim-flat));
    return p.floor_y_m*(1.-u*u*u*(u*(u*6.-15.)+10.));
}

// Cover the entire swept ball by balls on the segment centerline. Over each
// square of a ball's footprint, the closest horizontal point gives the lowest
// possible y on its lower hemisphere. This retains the full original radius.
CUDARL_HD inline double footprint_wet_gap(const pond_geometry_v1::Parameters& p,
        physics::V a,physics::V b,double radius) {
    const double dx=double(b.x)-a.x,dy=double(b.y)-a.y,dz=double(b.z)-a.z;
    const double length=hypot(hypot(dx,dy),dz);
    const int pieces=length>0.?4:1;
    const double outer=radius+.5*length/pieces, half=outer/4.;
    double gap=-fmax(double(a.y),double(b.y))-radius;
    for(int k=0;k<pieces;++k) {
        const double t=(k+.5)/pieces;
        for(int i=0;i<4;++i)for(int j=0;j<4;++j) {
            const double ox=(2*i-3)*half,oz=(2*j-3)*half;
            const double near_x=fmax(0.,fabs(ox)-half),near_z=fmax(0.,fabs(oz)-half);
            const double radicand=outer*outer-near_x*near_x-near_z*near_z;
            if(radicand<0.)continue;
            const double bottom=a.y+dy*t-sqrt(radicand);
            gap=fmin(gap,bottom-rectangle_bed_upper(p,a.x+dx*t+ox,a.z+dz*t+oz,half,half));
        }
    }
    return gap-1e-6;
}

// The lower surface of the capsule is the union of the lower hemispheres
// along its centerline. Bound their height and occupied footprint jointly.
// A patch is removed only after its entire gap exceeds the original pad.
// Unresolved patches, including budget exhaustion, keep the earlier bound.
enum class ProofExit { Certified, Surface, Witness, Stack, WorkLimit };
struct ProofTrace {int visits=0;ProofExit reason=ProofExit::Certified;};
template<int work_limit=8192>
CUDARL_HD inline double certify_capsule(const pond_geometry_v1::Parameters& p,
        physics::V a,physics::V b,double r,double earlier,ProofTrace* trace=nullptr) {
    constexpr double pad=1e-6;
    const double dx=double(b.x)-a.x,dy=double(b.y)-a.y,dz=double(b.z)-a.z;
    const double length=hypot(hypot(dx,dy),dz);
    double gap=-fmax(double(a.y),double(b.y))-r-pad;
    if(gap<=0.){if(trace)trace->reason=ProofExit::Surface;return earlier;}
    struct Patch {double t,u,v,ht,hu,hv;};
    Patch pending[48];pending[0]={.5,0.,0.,.5,1.,1.};
    int count=1;
    for(int visits=0;count && visits<work_limit;++visits){
        if(trace)++trace->visits;
        auto q=pending[--count];
        const double near_u=fmax(0.,fabs(q.u)-q.hu),near_v=fmax(0.,fabs(q.v)-q.hv);
        const double top=1.-near_u*near_u-near_v*near_v;
        if(top<0.)continue;
        const double x=a.x+dx*q.t+r*q.u,z=a.z+dz*q.t+r*q.v,y=a.y+dy*q.t;
        const double bed=rectangle_bed_upper(p,x,z,fabs(dx)*q.ht+r*q.hu,fabs(dz)*q.ht+r*q.hv);
        const double lo=y-fabs(dy)*q.ht-r*sqrt(top)-bed-pad;
        if(lo>0.){gap=fmin(gap,lo);continue;}
        const double center=1.-q.u*q.u-q.v*q.v;
        if(center>=0.){
            const auto ground=pond_geometry_v1::sample(p,x,z);
            if(!ground.valid || y-r*sqrt(center)-ground.height_m<=pad){
                if(trace)trace->reason=ProofExit::Witness;
                return earlier;
            }
        }
        if(count+2>48){if(trace)trace->reason=ProofExit::Stack;return earlier;}
        const double wt=length*q.ht,wu=r*q.hu,wv=r*q.hv;
        if(wt>=wu && wt>=wv){
            q.ht*=.5;q.t-=q.ht;pending[count++]=q;q.t+=2.*q.ht;
        }else if(wu>=wv){
            q.hu*=.5;q.u-=q.hu;pending[count++]=q;q.u+=2.*q.hu;
        }else{
            q.hv*=.5;q.v-=q.hv;pending[count++]=q;q.v+=2.*q.hv;
        }
        pending[count++]=q;
    }
    if(count && trace)trace->reason=ProofExit::WorkLimit;
    return count?earlier:fmax(earlier,gap);
}

// A positive broad result suffices for
// the substep guard. Metric callers can request refinement up to a band edge.
// Keep the original features and fixture generator stable for frozen replays.
CUDARL_HD inline double motion_wet_gap_m(const pond_geometry_v1::Parameters& pond,
    const physics::BodyState& body, const Snapshot& pose, double band_m=0.) {
    const double broad=submerged_gap_m(pond,body,pose);
#if defined(CUDARL_CLEARANCE_COUNTS) && defined(__CUDA_ARCH__)
    auto& counts=query_counts[band_m!=0.][blockIdx.x*blockDim.x+threadIdx.x];
    ++counts.queries;
#endif
#ifdef CUDARL_LOCAL_WET_CLEARANCE
    if (!pond_geometry_v1::valid_parameters(pond) || !physics::finite_vector(body.position)) return -1.;
    for (const auto& point:pose.spine_m) if (!physics::finite_vector(point)) return -1.;
    if (broad<=band_m) {
#if defined(CUDARL_CLEARANCE_COUNTS) && defined(__CUDA_ARCH__)
        ++counts.refined;
#endif
        const double min_axis=fmin(pond.water_radius_x_m,pond.water_radius_z_m);
        const double min_flat=fmin(pond.flat_radius_x_m/pond.water_radius_x_m,
                                   pond.flat_radius_z_m/pond.water_radius_z_m);
        const auto head=body.position*physics::scale;
        const auto section=[&](physics::V a,physics::V b,double radius,double best) {
            (void)best; // only the parallel-forecast build prunes with it
            const double sector=capsule_wet_gap(pond,a,b,radius,min_axis,min_flat);
#ifdef CUDARL_LOCAL_CAPSULE_FOOTPRINT
#if defined(CUDARL_PARALLEL_FORECAST) && defined(__CUDA_ARCH__)
            // Refinement can only increase this section's lower bound. Once it
            // is strictly above the running minimum it cannot change the result.
            if(sector>best)return sector;
#endif
            if(sector<=0.) {
#if defined(CUDARL_CLEARANCE_COUNTS) && defined(__CUDA_ARCH__)
                ++counts.footprints;
#endif
                const double footprint=fmax(sector,footprint_wet_gap(pond,a,b,radius));
#ifdef CUDARL_CERTIFY_CAPSULE
#if defined(CUDARL_PARALLEL_FORECAST) && defined(__CUDA_ARCH__)
                if(footprint>best)return footprint;
#endif
#if defined(CUDARL_CLEARANCE_COUNTS) && defined(__CUDA_ARCH__)
                if(footprint<=0.){
                    ProofTrace trace{};
                    const double result=certify_capsule(pond,a,b,radius,footprint,&trace);
                    ++counts.proofs;
                    counts.visits+=trace.visits;
                    counts.exhausted+=trace.reason==ProofExit::WorkLimit;
                    return result;
                }
#else
                if(footprint<=0.)return certify_capsule(pond,a,b,radius,footprint);
#endif
#endif
                return footprint;
            }
#endif
            return sector;
        };
        // No earlier section bounds the head: any value above every possible gap
        // works. (INFINITY is a float macro that overflows from 1e300 here.)
        double local=section(head,head,.011,1e300);
        for (int link=0;link<stations;++link) {
#if defined(CUDARL_PARALLEL_FORECAST) && defined(__CUDA_ARCH__)
            if(local<broad)return broad;
#endif
            local=fmin(local,section(pose.spine_m[link],pose.spine_m[link+1],.012,local));
        }
        return fmax(broad,local);
    }
#endif
    return broad;
}

inline constexpr double near_shore_m=.020;
// Refinement up to the 30 mm open-water exit is part of the metric.
CUDARL_HD inline double shoreline_clearance_m(const pond_geometry_v1::Parameters& pond,
        const physics::BodyState& body,const Snapshot& pose){
    return motion_wet_gap_m(pond,body,pose,.030);
}
} // namespace cudarl::flexible_tail

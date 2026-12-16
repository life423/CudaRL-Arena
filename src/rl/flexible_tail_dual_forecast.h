#pragma once
#include "rl/flexible_tail_maneuver_room.h"
#include <array>

namespace cudarl::flexible_tail::dual_forecast {
inline constexpr uint64_t identity=0x504c534532343031ULL;
constexpr int grid=129, count=15;
struct Bed { float head,tail; };
using Map=std::array<Bed,grid*grid>;

// The map is an observation accelerator. Height includes the lower hemisphere
// of the corresponding protective sphere. Native substep certification always
// uses continuous geometry. Cap the dry bed at the waterline for forecasts.
inline const Map& host_map(const pond_geometry_v1::Parameters& p) {
    static const Map table=[&] {
        Map out{};
        for(int j=0;j<grid;++j)for(int i=0;i<grid;++i){
            const double x=(2.*i/(grid-1)-1.)*p.water_radius_x_m*1.06;
            const double z=(2.*j/(grid-1)-1.)*p.water_radius_z_m*1.06;
            const auto height=[&](double r){
                double h=-1.;
                for(int ring=0;ring<=4;++ring){
                    const double a=ring*pond_geometry_v1::pi/8.;
                    const int samples=ring?16:1;
                    for(int n=0;n<samples;++n){
                        const double b=n*2.*pond_geometry_v1::pi/samples;
                        const auto q=pond_geometry_v1::sample(p,x+r*sin(a)*cos(b),z+r*sin(a)*sin(b));
                        h=fmax(h,fmin(0.,q.height_m)+r*cos(a));
                    }
                }
                return float(h);
            };
            out[j*grid+i]={height(.011),height(.012)};
        }
        return out;
    }();
    return table;
}
#ifdef __CUDACC__
static __device__ Bed device_map[grid*grid];
#endif
struct Pair {float held[count]{},pulse[count]{};bool valid=false;};
CUDARL_HD inline float bed(const Bed* table,float gx,float gz,bool head){
    gx=physics::clamp(gx,0.f,float(grid-1));gz=physics::clamp(gz,0.f,float(grid-1));
    const int i=int(fminf(gx,grid-2)),j=int(fminf(gz,grid-2));
    const float u=gx-i,v=gz-j;
    const auto h=[&](int k){return head?table[k].head:table[k].tail;};
    const int k=j*grid+i;
    return (1-v)*((1-u)*h(k)+u*h(k+1))+v*((1-u)*h(k+grid)+u*h(k+grid+1));
}
// A CUDA worker can request one column. The ordinary caller still gets both
// full vectors. Column a is held, count+a is released after the first request.
template<bool single_column=false>
CUDARL_HD inline Pair forecast(const fast::World& w,const pond_geometry_v1::Parameters& p,bool qualified=false,
                               int column=0){
    Pair out;
    const auto now=fast::feedback_sample(w);
    if(!now.reliable||w.fault!=fast::Healthy)return out;
    auto horizontal=now.velocity_m_s;horizontal.y=0;
    const float speed=physics::norm(horizontal);
    if(!(speed>=.003f))return out;
#ifdef __CUDA_ARCH__
    const Bed* table=device_map;
#else
    const Bed* table=host_map(p).data();
#endif
    const auto dir=horizontal/speed;
    const auto previous=fast::feedback_sample(w,25);
    const float omega=previous.reliable?yaw_offset_error(previous.velocity_m_s,horizontal)/.5f:0.f;
    const float held_error=yaw_offset_error(horizontal,w.navigation.motion.request.heading);
    const auto shape=maneuver_room::envelope(w,p);
    const float sx=float((grid-1)/2./(p.water_radius_x_m*1.06)),sz=float((grid-1)/2./(p.water_radius_z_m*1.06));
    const auto gap=[&](physics::V com,float theta){
        const float c=cosf(theta),s=sinf(theta);
        float minimum=-shape.high_y;
        for(int k=0;k<stations+2;++k){
            const auto d=shape.offset[k];
            const float x=com.x+c*d.x+s*d.z,z=com.z+c*d.z-s*d.x;
            minimum=fminf(minimum,com.y+d.y-bed(table,(grid-1)*.5f+x*sx,(grid-1)*.5f+z*sz,k==0));
        }
        return minimum-1e-6f;
    };
    const float initial=gap(w.pose.com_m,0.f);
    const auto clearance_at=[&](physics::V com,float theta){
        auto pose=w.pose;auto body=w.navigation.motion.body;
        const auto rotation=physics::axis_rotation({0,1,0},theta);
        body.position=(com+rotation.rotate(shape.offset[0]))/physics::scale;
        for(int k=0;k<=stations;++k)pose.spine_m[k]=com+rotation.rotate(shape.offset[k+1]);
        pose.com_m=com;
        return float(shoreline_clearance_m(p,body,pose));
    };
    const float current=qualified?float(shoreline_clearance_m(p,w.navigation.motion.body,w.pose)):initial;
    constexpr float dt=.8f;
    const int first=single_column?column%count:0;
    for(int a=first;a<(single_column?first+1:count);++a){
        const auto r=maneuver_room::response(a);const auto rel=maneuver_room::release(a/5);
        const float target_rate=r.rate_deg_s*pi/180.f;
        const float requested=(a%5-2)*4.f*pi/180.f;
        const bool straight=a%5==2;
        const float pivot=straight?0.f:dt;
        const auto turning=[&](float t){return target_rate*t+(omega-target_rate)*r.rate_tau_s*(-expm1f(-t/r.rate_tau_s));};
        const float theta0=turning(pivot),omega0=target_rate+(omega-target_rate)*expf(-pivot/r.rate_tau_s);
        const float target=rel.gain*remainderf(held_error+requested*pivot-theta0,2.f*pi);
        const auto turn_speed=[&](float t){return r.speed_mm_s*.001f+(speed-r.speed_mm_s*.001f)*expf(-t/r.speed_tau_s);};
        const float speed0=turn_speed(pivot);
        const int start_pulse=single_column && !straight && column>=count ? 1:0;
        for(int pulse=start_pulse;pulse<(single_column?start_pulse+1:(straight?1:2));++pulse){
            float minimum=initial;auto com=w.pose.com_m,closest=com;float closest_angle=0.f;
            for(int step=0;step<30;++step){
                const bool release=straight||(pulse&&step>=1);
                const auto angle=[&](float t){
                    if(!release)return turning(t);
                    const float d=t-pivot,e=expf(-d/rel.course_tau_s);
                    return theta0+target*(1-e)+(omega0-target/rel.course_tau_s)*d*e;
                };
                const float t=(step+.5f)*dt,theta=angle(t);
                const float v=release?rel.speed_mm_s*.001f+(speed0-rel.speed_mm_s*.001f)*expf(-(t-pivot)/rel.speed_tau_s):turn_speed(t);
                const float c=cosf(theta),s=sinf(theta);
                com.x+=dt*v*(dir.x*c+dir.z*s);com.z+=dt*v*(dir.z*c-dir.x*s);
                const float endpoint_angle=angle((step+1)*dt),estimate=gap(com,endpoint_angle);
                if(estimate<minimum){minimum=estimate;closest=com;closest_angle=endpoint_angle;}
            }
            // The map nominates a bottleneck pose. Read the reported clearance
            // there with the same capsule/bed geometry used by qualification.
            (pulse?out.pulse[a]:out.held[a])=qualified?fminf(current,clearance_at(closest,closest_angle)):minimum;
        }
        if(straight)out.pulse[a]=out.held[a];
    }
    out.valid=true;return out;
}
}

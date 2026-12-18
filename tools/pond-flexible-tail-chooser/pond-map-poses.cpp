// Static cross-check for the endurance map. No simulation, decisions or rewards.
#include "habitat_config.h"
#include "rl/flexible_tail_chooser.h"
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>

#ifndef CUDARL_CERTIFY_CAPSULE
#error Use the local whole-body clearance configuration
#endif

namespace t = cudarl::flexible_tail;
namespace c = t::chooser;
struct Fit { int broad=0, local=0; double best=-1; };

Fit check(const t::NavigationWorld& ref, int x, int z) {
    Fit f;
    for(int i=0; i<8; ++i){
        c::World w{};
        c::initialize(w,ref,{x*c::cell_size_m,0.f,z*c::cell_size_m},(45.f*i)*(t::pi/180.f));
        if(w.fault)throw std::runtime_error("Invalid reference placement");
        const auto& body=w.navigation.motion.body;
        const double gap=t::shoreline_clearance_m(larger_pond,body,w.pose);
        f.local+=gap>0.;
        f.broad+=t::submerged_gap_m(larger_pond,body,w.pose)>0.;
        f.best=std::max(f.best,gap);
    }
    return f;
}

int main(int argc,char** argv)try{
    if(argc!=3||std::filesystem::exists(argv[2]))throw std::runtime_error("Expected STARTS NEW_CSV");
    const auto starts=t::read_navigation_worlds(argv[1]);
    if(starts.size()!=12)throw std::runtime_error("Expected endurance fixture archive");
    std::ofstream out(argv[2]);
    out.exceptions(std::ios::badbit|std::ios::failbit);
    out<<"x_index,z_index,depth_mm,reference_yaws,local_yaws,best_bound_mm\n";
    const int nx=int(std::ceil(larger_pond.water_radius_x_m/c::cell_size_m));
    const int nz=int(std::ceil(larger_pond.water_radius_z_m/c::cell_size_m));
    int cells=0;
    for(int x=-nx;x<=nx;++x)for(int z=-nz;z<=nz;++z){
        const auto initial=check(starts.front(),x,z);
        if(!initial.broad)continue;
        ++cells;
        for(int mm:{72,75,80}){
            auto pose=starts.front();
            if(mm!=72){
                const float dy=-.001f*mm-t::snapshot(pose.motion.body).com_m.y;
                pose.motion.body.position.y+=dy/cudarl::physics::scale;
                for(int j=0;j<pose.leg_count;++j)pose.legs[j].goal_m.y=-.001f*mm;
            }
            if(std::abs(t::snapshot(pose.motion.body).com_m.y+.001f*mm)>1.e-6f)
                throw std::runtime_error("Depth mismatch");
            const auto fit=mm==72?initial:check(pose,x,z);
            out<<x<<','<<z<<','<<mm<<','<<fit.broad<<','<<fit.local<<','<<1000.*fit.best<<'\n';
        }
    }
    out.close();
    std::cout<<cells<<" official centers checked at three depths\n";
    return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}

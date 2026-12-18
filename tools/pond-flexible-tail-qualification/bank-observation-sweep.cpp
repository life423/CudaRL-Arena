#define main archived_rate_evaluator_main
#include "../pond-flexible-tail-chooser/rate-evaluate.cpp"
#undef main

// Static observation and geometry queries only: no policy inference or steps.
int main(int argc, char** argv) {
    if(argc!=3) return 2;
    Models m; m.starts=tail::read_navigation_worlds(argv[1]);
    m.motor.kind=tail::steering::Kind::ProgramNonlinear;
    m.config.study=tail::steering::Study::Rate;
    std::ofstream out(argv[2]); out<<std::setprecision(12);
    out<<"phase,angle_deg,gap_mm,x,z,nx,ny,nz,finite_nx,finite_ny,finite_nz,obs_normal_forward,obs_normal_up,obs_normal_right,obs_gap,obs_ahead_near,obs_ahead_far,obs_left_near,obs_right_near,valid\n";
    for(int phase:{8,9}) for(int degree=0;degree<360;++degree){
        const float a=degree*tail::pi/180.f;
        const float heading=-float(degree)-90.f;
        auto start=place_shore_fixture(m,phase,std::cos(a),std::sin(a),heading,.015,"sweep");
        chooser::World w{}; const auto& src=m.starts.at(phase);
        chooser::initialize(w,src,horizontal_place(start,src),yaw_offset(start,src),m.motor.kind,m.config);
        if(w.fault) return 3;
        const auto& body=w.motor.navigation.motion.body; const auto& pose=w.pose;
        const auto q=cudarl::pond_geometry_v1::sample(larger_pond,pose.com_m.x,pose.com_m.z);
        constexpr double h=0.00001;
        const auto xp=cudarl::pond_geometry_v1::sample(larger_pond,pose.com_m.x+h,pose.com_m.z);
        const auto xm=cudarl::pond_geometry_v1::sample(larger_pond,pose.com_m.x-h,pose.com_m.z);
        const auto zp=cudarl::pond_geometry_v1::sample(larger_pond,pose.com_m.x,pose.com_m.z+h);
        const auto zm=cudarl::pond_geometry_v1::sample(larger_pond,pose.com_m.x,pose.com_m.z-h);
        double dx=(xp.height_m-xm.height_m)/(2*h),dz=(zp.height_m-zm.height_m)/(2*h),n=std::hypot(dx,1.,dz);
        float obs[tail::bank::inputs]; auto course=body.orientation.rotate({.008f,0,0}); course.y=0;
        tail::bank::observe(body,pose,larger_pond,course,true,obs);
        out<<phase<<','<<degree<<','<<1000*tail::submerged_gap_m(larger_pond,body,pose)<<','<<pose.com_m.x<<','<<pose.com_m.z<<','
           <<q.normal.x<<','<<q.normal.y<<','<<q.normal.z<<','<<-dx/n<<','<<1/n<<','<<-dz/n<<','
           <<obs[1]<<','<<obs[2]<<','<<obs[3]<<','<<obs[0]<<','<<obs[6]<<','<<obs[7]<<','<<obs[8]<<','<<obs[10]<<','<<obs[15]<<'\n';
    }
    return out?0:4;
}

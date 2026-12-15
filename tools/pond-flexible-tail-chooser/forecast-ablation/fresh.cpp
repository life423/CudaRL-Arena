// Offline replication using the frozen native ablation simulator and forecast definitions.
#include "fresh-context.inc"
namespace fresh {
using namespace ablation;
std::ofstream output(const fs::path& p,const char* columns) {
    std::ofstream f(p);f.exceptions(std::ios::failbit|std::ios::badbit);
    f<<std::setprecision(12)<<columns<<'\n';return f;
}
int study(int argc,char** argv) {
    if(argc!=10) throw std::runtime_error("Expected gait motor chooser archive output seed depth family direction");
    Models m;
    m.gait=tail::read_navigation_weights(argv[1],tail::NavigationMode::Gait);
    m.motor=tail::steering::read_model(argv[2]);
    m.policy=chooser::read_weights(argv[3],&m.distant_feedback);
    m.starts=tail::read_navigation_worlds(argv[4]);
    m.config.study=tail::steering::Study::Rate;m.config.material=tail::steering::read_material("0");
    m.packed_motor=m.motor.weights;
    m.packed_motor.insert(m.packed_motor.end(),m.motor.frozen_skip.begin(),m.motor.frozen_skip.end());
    if(m.distant_feedback!=6 || m.motor.material!=m.config.material || m.starts.size()!=12)throw std::runtime_error("Model mismatch");
    const fs::path dir=argv[5];if(!fs::create_directory(dir))throw std::runtime_error("Output exists");
    const uint32_t seed=uint32_t(std::stoul(argv[6],nullptr,0));
    const int depth=std::stoi(argv[7]),family=std::stoi(argv[8]),sign=std::stoi(argv[9]);
    auto draw=[&](int k){return cudarl::rng::uniform(seed,depth*16+family*2+int(sign<0),k);};
    const int phase=draw(0)<.5f?8:9;
    const float az=360.f*draw(1),x=cosf(radians(az)),z=sinf(radians(az));
    const float offset=sign*(family==0?35+20*draw(2):family==1?86+8*draw(2):120+20*draw(2));
    const float gap=family==0?24+16*draw(3):8+10*draw(3);
    float heading=angle({x,0,z})+offset;
    World w{};
    for(int i=0;i<5;++i){
        const auto start=place_shore_fixture(m,phase,x,z,heading,gap*.001,"fresh",true);
        w=moving_start_validation::placed(m,start);
        const double delta=std::remainder(angle(outward(w))+offset-angle(w.pose.com_velocity_m_s),360.);
        if(std::abs(delta)<.02)break;
        heading+=float(delta);
    }
    const auto initial_angle=std::remainder(angle(w.pose.com_velocity_m_s)-angle(outward(w)),360.);
    if(w.fault || !(gap_mm(w)>0) || std::abs(-1000*w.pose.com_m.y-depth)>.01 ||
       physics::norm(horizontal(w.pose.com_velocity_m_s))<.006 || std::abs(std::remainder(initial_angle-offset,360.))>1.)
        throw std::runtime_error("Invalid initial geometry");
    auto init=output(dir/"start.csv","seed,depth,family,sign,phase,azimuth_deg,target_bearing,actual_bearing,target_gap_mm,actual_gap_mm,x,z");
    init<<seed<<','<<depth<<','<<family<<','<<sign<<','<<phase<<','<<az<<','<<offset<<','<<initial_angle<<','<<gap<<','<<gap_mm(w)<<','<<w.pose.com_m.x<<','<<w.pose.com_m.z<<'\n';
    auto rows=output(dir/"windows.csv","tick,action,pulse,valid,fault,steps,min_native_mm,near_seconds,current_mm,body_mm,start_gap_mm,start_speed,endpoint_s,com_error_mm,current_body_err_deg,body_err_deg");
    Net actor(chooser::actor_spec());actor.params()=m.policy;
    while(!w.fault && w.accepted_substeps<=6400) {
        if(chooser::ready(w)){
            float obs[chooser::inputs];const int choice=greedy_action(actor,w,obs);
            const int tick=int(w.accepted_substeps/640);
            if(tick==1 || tick==3 || tick==10){
                const auto base=df::forecast(w.motor,larger_pond,true);
                for(int a=0;a<15;++a)for(int pulse=0;pulse<(a%5==2?1:2);++pulse){
                    double gap_pred[2]{};
                    std::array<df::TrialPoint,30> track[2];
                    if(base.valid)for(int variant=0;variant<2;++variant){
                        df::trial={};df::trial.active=true;df::trial.model=variant;df::trial.action=a;df::trial.pulse=pulse;
                        const auto p=df::forecast(w.motor,larger_pond,true);df::trial.active=false;
                        gap_pred[variant]=1000.*(pulse?p.pulse[a]:p.held[a]);
                        std::copy_n(df::trial.points,30,track[variant].begin());
                        if(!variant && gap_pred[0]!=1000.*(pulse?base.pulse[a]:base.held[a]))throw std::runtime_error("Baseline differs");
                    }
                    const auto actual=replay(w,a,pulse,m.gait,m.packed_motor);
                    rows<<tick<<','<<a<<','<<pulse<<','<<base.valid<<','<<actual.fault<<','<<actual.steps<<','<<actual.guard<<','<<actual.longest;
                    for(double g:gap_pred){rows<<',';if(base.valid)rows<<g;}
                    rows<<','<<gap_mm(w)<<','<<1000.*physics::norm(velocity(w));
                    if(base.valid&&!actual.line.empty()){
                        const int end=int(actual.line.size())-1;
                        const auto& pos=track[0][end].com;
                        const auto& measured=actual.line.back();
                        const auto head=w.motor.navigation.motion.body.orientation.rotate({1,0,0});
                        rows<<','<<(end+1)*.8<<','<<1000.*physics::norm(horizontal(pos-measured.com));
                        for(auto& v:track)rows<<','<<std::remainder(angle(head)+v[end].body*180./tail::pi-measured.body,360.);
                    }else rows<<",,,,";
                    rows<<'\n';
                }
                if(tick==10)break;
            }
            if(!chooser::accept(w,choice))throw std::runtime_error("Prefix request rejected");
        }
        chooser::advance(w,m.gait.data(),m.packed_motor.data(),larger_pond,4);
    }
    std::cout<<"prefix_substeps="<<w.accepted_substeps<<" fault="<<w.fault<<'\n';
    return 0;
}
}
int main(int argc,char** argv){try{return fresh::study(argc,argv);}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}

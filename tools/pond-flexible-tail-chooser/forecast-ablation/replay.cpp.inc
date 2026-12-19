namespace ablation {
using namespace bank_swap;
namespace df=tail::dual_forecast;
struct Native {
    int fault=0, steps=0;
    double guard=FLT_MAX, longest=0;
    std::vector<df::TrialPoint> line;
};
Native replay(World w,int a,bool pulse,const std::vector<float>& gait,const std::vector<float>& motor) {
    Native result;
    w.motor.min_gap_m=w.min_gap_m=FLT_MAX;
    double near=0;
    for(int t=0;t<30 && !w.fault;++t){
        if(!chooser::accept(w,pulse&&t?a/5*5+2:a))throw std::runtime_error("Invalid native request");
        while(!chooser::ready(w)&&!w.fault){
            const auto step=chooser::advance(w,gait.data(),motor.data(),larger_pond,4);
            result.steps+=step.accepted_substeps;
            result.guard=std::min(result.guard,1000.*w.min_gap_m);
            if(!w.fault){
                const double gap=gap_mm(w);
                if(gap>0 && gap<=20. && physics::norm(velocity(w))>=.006f)near+=step.controls*.02;
                else near=0;
                result.longest=std::max(near,result.longest);
            }
        }
        if(!w.fault) {
            const auto v=tail::fast::feedback_sample(w.motor).velocity_m_s;
            const auto f=w.motor.navigation.motion.body.orientation.rotate({1,0,0});
            result.line.push_back({w.pose.com_m,float(angle(v)),float(angle(f))});
        }
    }
    result.fault=w.fault;
    if(!w.fault && result.steps!=19200)throw std::runtime_error("Incomplete safe window");
    return result;
}
int run(int argc,char** argv){
    if(argc!=8)throw std::runtime_error("Expected gait motor state checkpoint-dir output fixture diag|test");
    auto gait=tail::read_navigation_weights(argv[1],tail::NavigationMode::Gait);
    auto motor=tail::steering::read_model(argv[2]);motor.weights.insert(motor.weights.end(),motor.frozen_skip.begin(),motor.frozen_skip.end());
    const auto bytes=cp::read(argv[3]);cp::Reader reader{bytes};
    if(reader.value<uint32_t>()!=1)throw std::runtime_error("Incompatible state");auto w=reader.value<World>();reader.finish();
    if(w.accepted_substeps!=1920||!chooser::ready(w))throw std::runtime_error("Invalid initial decision");
    const auto weights=load_weights(argv[4],1,{});Net actor(chooser::actor_spec());actor.params()=weights.actor;
    const fs::path out=argv[5];if(!fs::create_directory(out))throw std::runtime_error("Output exists");
    const std::string name=argv[6];const bool diag=std::string(argv[7])=="diag";
    std::ofstream rows(out/"windows.csv"),paths(out/"paths.csv"),prefix(out/"prefix.csv");
    for(auto* f:{&rows,&paths,&prefix}){f->exceptions(std::ios::badbit|std::ios::failbit);*f<<std::setprecision(11);}
    rows<<"fixture,tick,action,pulse,valid,fault,accepted_substeps,min_guard_mm,near_seconds,current_mm,body_mm,persistence_mm,both_mm\n";
    paths<<"tick,action,pulse,model,horizon,x,z,course_deg,body_deg\n";
    prefix<<"tick,action,gap_mm,observed,valid\n";
    bool saw_band=false,previous_band=false;
    for(int tick=3;tick<=120&&!w.fault;++tick){
        float obs[chooser::inputs];
        int choice=greedy_action(actor,w,obs);
        const double gap=gap_mm(w);
        const bool band=gap<=20;
        const bool sample=diag?(tick==99||tick==101):(tick==3||tick==6||tick%10==0||(!saw_band&&band&&!previous_band));
        const auto all=df::forecast(w.motor,larger_pond,true);
        prefix<<tick<<','<<choice<<','<<gap<<','<<sample<<','<<all.valid<<'\n';
        if(sample){
            for(int a=0;a<15;++a)for(int pulse=0;pulse<(a%5==2?1:2);++pulse){
                if(diag && (a!=choice || pulse!=int(tick==99)))continue;
                const auto f=w.motor.navigation.motion.body.orientation.rotate({1,0,0});
                const auto v=tail::fast::feedback_sample(w.motor).velocity_m_s;
                double gaps[4]{};
                auto point=[&](int model,double t,V pos,double course,double body){
                    paths<<tick<<','<<a<<','<<pulse<<','<<model<<','<<t<<','<<pos.x<<','<<pos.z<<','<<course<<','<<body<<'\n';
                };
                for(int m=0;m<4&&all.valid;++m){
                    df::trial={};df::trial.active=true;df::trial.action=a;df::trial.pulse=pulse;df::trial.model=m;
                    auto p=df::forecast(w.motor,larger_pond,true);df::trial.active=false;
                    gaps[m]=1000.*(pulse?p.pulse[a]:p.held[a]);
                    if(m==0 && gaps[m]!=1000.*(pulse?all.pulse[a]:all.held[a]))throw std::runtime_error("Unmodified forecast did not reproduce");
                    if(diag){
                        point(m,0,w.pose.com_m,angle(v),angle(f));
                        for(int t=0;t<30;++t){auto x=df::trial.points[t];point(m,(t+1)*.8,x.com,angle(v)+x.course*180./tail::pi,angle(f)+x.body*180./tail::pi);}
                    }
                }
                const auto native=replay(w,a,pulse,gait,motor.weights);
                if(diag){
                    point(-1,0,w.pose.com_m,angle(v),angle(f));
                    for(size_t j=0;j<native.line.size();++j){
                        auto x=native.line[j];point(-1,(j+1)*.8,x.com,x.course,x.body);
                    }
                }
                rows<<name<<','<<tick<<','<<a<<','<<pulse<<','<<all.valid<<','<<native.fault<<','<<native.steps<<','<<native.guard<<','<<native.longest;
                for(double g:gaps){rows<<',';if(all.valid)rows<<g;}rows<<'\n';
            }
        }
        if(band)saw_band=true;
        previous_band=band;
        if(!chooser::accept(w,choice))throw std::runtime_error("Invalid prefix request");
        while(!chooser::ready(w)&&!w.fault)chooser::advance(w,gait.data(),motor.weights.data(),larger_pond,4);
    }
    std::cout<<"Prefix end "<<w.accepted_substeps/800.<<" s, fault "<<w.fault<<"\n";
    return 0;
}
}
int main(int argc,char** argv){try{return ablation::run(argc,argv);}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}

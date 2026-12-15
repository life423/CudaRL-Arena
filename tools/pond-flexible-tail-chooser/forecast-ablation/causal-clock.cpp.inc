namespace fresh {
struct CausalClock {Phase phase;bool anchored;};
CausalClock clock_at_decision(const World& w,const Beat& beat,const Phase& old){
    const auto& fb=w.motor.beat_feedback;
    if(fb.last_positive_sample<0)return {old,false};
    const double age=(fb.previous_sample-fb.last_positive_sample)/800.;
    if(age<0)throw std::runtime_error("Crossing in future");
    if(age>2*old.period)return {old,false};
    const auto n=beat.frames.size();
    const size_t index=size_t(std::llround(age/old.period*n))%n;
    return {{index,old.period,bearing(w)-beat.frames[index].bearing},true};
}
void diagnose(Models& m,World w,const fs::path& dir){
    const auto beat=read_beat("assets/research-evidence/pond-flexible-tail-sweep-v1/qualified/calibration/beat.txt");
    const std::string label=dir.filename().string();const bool reuse=label.rfind("prior-",0)==0;
    std::ifstream archive;
    if(reuse)archive.open(fs::path("assets/research-evidence/pond-flexible-tail-sweep-v1/qualified")/label.substr(6)/"windows.csv");
    std::string line;if(reuse&&!std::getline(archive,line))throw std::runtime_error("Missing outcomes");
    auto rows=output(dir/"windows.csv","tick,action,pulse,anchored,phase_old,phase_new,measured_period,period_s,fault,steps,near_s,current_mm,sweep_mm,causal_mm");
    Net actor(chooser::actor_spec());actor.params()=m.policy;
    while(!w.fault&&w.accepted_substeps<=1920){
        if(chooser::ready(w)){
            const int tick=w.accepted_substeps/640;
            if(tick==1||tick==3){
                const auto init=shape(w);const auto old=match(w,beat);const auto clock=clock_at_decision(w,beat,old);
                std::vector<Shape> original(481),updated(481);
                for(int n=1;n<=480;++n){original[n]=prediction_shape(init,beat,old,n*.05f);updated[n]=prediction_shape(init,beat,clock.phase,n*.05f);}
                for(int a=0;a<15;++a)for(int pulse=0;pulse<(a%5==2?1:2);++pulse){
                    df::trial={};df::trial.active=true;df::trial.action=a;df::trial.pulse=pulse;
                    auto f=df::forecast(w.motor,larger_pond,true);if(!f.valid)throw std::runtime_error("Unavailable reference");
                    const float reference=(pulse?f.pulse[a]:f.held[a])*1000;
                    df::trial.model=1;f=df::forecast(w.motor,larger_pond,true);df::trial.active=false;
                    float base=float(gap_mm(w)*.001),test=base;V from=w.pose.com_m;float yaw=0;
                    for(int j=0;j<30;++j){
                        auto to=df::trial.points[j];
                        for(int k=1;k<=16;++k){
                            float u=k/16.f;auto com=from+(to.com-from)*u;float theta=yaw+u*remainderf(to.body-yaw,2*tail::pi);
                            base=std::min(base,gap(w,original[16*j+k],com,theta));
                            test=std::min(test,gap(w,updated[16*j+k],com,theta));
                        }
                        from=to.com;yaw=to.body;
                    }
                    int fault,steps;double near;
                    if(reuse){
                        if(!std::getline(archive,line))throw std::runtime_error("Missing window");
                        std::istringstream in(line);std::vector<std::string> fields;std::string field;
                        while(std::getline(in,field,','))fields.push_back(field);
                        if(fields.size()!=12||std::stoi(fields[0])!=tick||std::stoi(fields[1])!=a||std::stoi(fields[2])!=pulse||
                           std::abs(std::stod(fields[7])-reference)>.001||std::abs(std::stod(fields[10])-base*1000)>.001)
                            throw std::runtime_error("Archive mismatch");
                        fault=std::stoi(fields[4]);steps=std::stoi(fields[5]);near=std::stod(fields[6]);
                    }else{
                        const auto actual=replay(w,a,pulse,m.gait,m.packed_motor);
                        fault=actual.fault;steps=actual.steps;near=actual.longest;
                    }
                    rows<<tick<<','<<a<<','<<pulse<<','<<clock.anchored<<','<<old.index<<','<<clock.phase.index<<','<<w.motor.beat_feedback.complete_periods<<','<<old.period<<','<<fault<<','<<steps<<','<<near<<','<<reference<<','<<base*1000<<','<<test*1000<<'\n';
                }
                if(tick==3)break;
            }
            float obs[chooser::inputs];if(!chooser::accept(w,greedy_action(actor,w,obs)))throw std::runtime_error("Prefix request");
        }
        chooser::advance(w,m.gait.data(),m.packed_motor.data(),larger_pond,4);
    }
    std::cout<<"prefix_substeps="<<w.accepted_substeps<<" fault="<<w.fault<<'\n';
}
}
int main(int argc,char** argv){try{return fresh::study(argc,argv);}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}

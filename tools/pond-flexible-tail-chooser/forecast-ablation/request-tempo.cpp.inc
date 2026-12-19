namespace fresh {
constexpr int bins=4;
const double edges[bins+1]={0,4,8,12,24};
struct Tempo {double hz[15][2][bins]{};};
Tempo read_tempo(){
    std::ifstream f("assets/research-evidence/pond-flexible-tail-request-tempo-v1/frequencies.txt");f.exceptions(std::ios::failbit|std::ios::badbit);
    Tempo table;
    for(int a=0;a<15;++a)for(int p=0;p<(a%5==2?1:2);++p)for(int k=0;k<bins;++k){
        int ac,pc,kc;double hz;f>>ac>>pc>>kc>>hz;
        if(ac!=a||pc!=p||kc!=k||!(hz>0))throw std::runtime_error("Invalid frequency table");
        table.hz[a][p][k]=hz;
    }
    return table;
}
double elapsed_cycles(const double* hz,double t){
    double cycles=0;
    for(int k=0;k<bins && t>edges[k];++k)cycles+=hz[k]*(std::min(t,edges[k+1])-edges[k]);
    return cycles;
}
std::vector<double> crossings;int index=0;float previous_rate=0;int direction=0;double candidate=-1;
void capture_rate(const physics::BodyState& b,const tail::Snapshot&,float){
    const float rate=b.velocity[6];++index;
    if(previous_rate<=0 && rate>0)candidate=index-1+double(-previous_rate)/(rate-previous_rate);
    const int sign=rate>.02f?1:rate<-.02f?-1:0;
    if(sign){
        if(sign>0 && direction<0 && candidate>=0){crossings.push_back(candidate/800.);candidate=-1;}
        direction=sign;
    }
    previous_rate=rate;
}
void open_water(Models& m,const fs::path& dir,uint32_t seed,int depth,int role,int sign){
    const int phase_row=sign>0?8:9;
    auto draw=[&](int k){return cudarl::rng::uniform(seed,depth*4+int(sign<0),k);};
    Start start{"interior",size_t(phase_row),.18f*(draw(0)-.5f),.18f*(draw(1)-.5f),360.f*draw(2)};
    auto w=moving_start_validation::placed(m,start);
    Net actor(chooser::actor_spec());actor.params()=m.policy;
    const int ticks=3+int(draw(3)*7);
    while(w.accepted_substeps<ticks*640&&!w.fault){
        if(chooser::ready(w)){float obs[chooser::inputs];if(!chooser::accept(w,greedy_action(actor,w,obs)))throw std::runtime_error("Invalid prefix");}
        chooser::advance(w,m.gait.data(),m.packed_motor.data(),larger_pond,4);
    }
    const auto fb=tail::fast::whole_beat_sample(w.motor);
    if(w.fault||!chooser::ready(w)||w.accepted_substeps!=ticks*640||!fb.period_measured||gap_mm(w)<=20)
        throw std::runtime_error("Invalid open-water decision");
    auto fixture=output(dir/"start.csv","depth,phase_row,prefix_s,x_m,y_m,z_m,heading_deg,incoming_period_s,role");
    fixture<<depth<<','<<phase_row<<','<<ticks*.8<<','<<w.pose.com_m.x<<','<<w.pose.com_m.y<<','<<w.pose.com_m.z<<','<<start.heading_deg<<','<<fb.period_s<<','<<role<<'\n';
    auto events=output(dir/"crossings.csv","action,pulse,t_s");
    auto runs=output(dir/"swims.csv","action,pulse,accepted_steps,fault,minimum_guard_mm,period_s,crossings");
    for(int a=0;a<15;++a)for(int p=0;p<(a%5==2?1:2);++p){
        crossings.clear();index=0;previous_rate=w.motor.navigation.motion.body.velocity[6];
        direction=previous_rate>.02f?1:previous_rate<-.02f?-1:0;candidate=-1;
        tail::inspect_pose=capture_rate;const auto native=replay(w,a,p,m.gait,m.packed_motor);tail::inspect_pose=nullptr;
        runs<<a<<','<<p<<','<<native.steps<<','<<native.fault<<','<<native.guard<<','<<fb.period_s<<','<<crossings.size()<<'\n';
        for(auto t:crossings)events<<a<<','<<p<<','<<t<<'\n';
    }
}
void shore(Models& m,World w,const fs::path& dir){
    const auto table=read_tempo();const auto beat=read_beat("assets/research-evidence/pond-flexible-tail-sweep-v1/qualified/calibration/beat.txt");
    const auto label=dir.filename().string();const bool reuse=label.rfind("prior-",0)==0;
    std::ifstream archive;std::string line;
    if(reuse){archive.open(fs::path("assets/research-evidence/pond-flexible-tail-causal-clock-v1")/label/"windows.csv");if(!std::getline(archive,line))throw std::runtime_error("Missing archive");}
    Net actor(chooser::actor_spec());actor.params()=m.policy;
    auto rows=output(dir/"windows.csv","tick,action,pulse,fault,steps,near_s,current_mm,clock_mm,tempo_mm");
    while(!w.fault && w.accepted_substeps<=1920){
        if(chooser::ready(w)){
            const int tick=w.accepted_substeps/640;
            if(tick==1||tick==3){
                auto init=shape(w);auto clock=clock_at_decision(w,beat,match(w,beat)).phase;
                for(int a=0;a<15;++a)for(int p=0;p<(a%5==2?1:2);++p){
                    df::trial={};df::trial.active=true;df::trial.action=a;df::trial.pulse=p;
                    auto f=df::forecast(w.motor,larger_pond,true);if(!f.valid)throw std::runtime_error("Unavailable forecast");
                    float ref=1000*(p?f.pulse[a]:f.held[a]);df::trial.model=1;df::forecast(w.motor,larger_pond,true);df::trial.active=false;
                    float old=float(.001*gap_mm(w)),test=old,yaw=0;V from=w.pose.com_m;
                    for(int j=0;j<30;++j){
                        auto to=df::trial.points[j];
                        for(int k=1;k<=16;++k){
                            float u=k/16.f,t=(16*j+k)*.05f;V com=from+(to.com-from)*u;
                            float theta=yaw+u*remainderf(to.body-yaw,2*tail::pi);
                            old=std::min(old,gap(w,prediction_shape(init,beat,clock,t),com,theta));
                            float adjusted_t=float(clock.period*elapsed_cycles(table.hz[a][p],t));
                            test=std::min(test,gap(w,prediction_shape(init,beat,clock,adjusted_t),com,theta));
                        }
                        from=to.com;yaw=to.body;
                    }
                    int fault,steps;double near;
                    if(reuse){
                        if(!std::getline(archive,line))throw std::runtime_error("Missing paired outcome");
                        std::istringstream in(line);std::vector<std::string> fields;std::string field;while(std::getline(in,field,','))fields.push_back(field);
                        if(fields.size()!=14||std::stoi(fields[0])!=tick||std::stoi(fields[1])!=a||std::stoi(fields[2])!=p||std::abs(std::stod(fields[11])-ref)>.001||std::abs(std::stod(fields[13])-old*1000)>.001)throw std::runtime_error("Archived predictor drift");
                        fault=std::stoi(fields[8]);steps=std::stoi(fields[9]);near=std::stod(fields[10]);
                    }else{const auto n=replay(w,a,p,m.gait,m.packed_motor);fault=n.fault;steps=n.steps;near=n.longest;}
                    rows<<tick<<','<<a<<','<<p<<','<<fault<<','<<steps<<','<<near<<','<<ref<<','<<1000*old<<','<<1000*test<<'\n';
                }
                if(tick==3)break;
            }
            float obs[chooser::inputs];if(!chooser::accept(w,greedy_action(actor,w,obs)))throw std::runtime_error("Invalid prefix");
        }
        chooser::advance(w,m.gait.data(),m.packed_motor.data(),larger_pond,4);
    }
    std::cout<<"prefix_substeps="<<w.accepted_substeps<<" fault="<<w.fault<<'\n';
}
}
int main(int argc,char** argv){try{return fresh::study(argc,argv);}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}

struct Track {df::Trial data; float baseline; bool valid;};
Track track(const World& w,int action,int pulse,int model=0){
    df::trial={};df::trial.active=true;df::trial.model=model;df::trial.action=action;df::trial.pulse=pulse;
    auto pair=df::forecast(w.motor,larger_pond,true);df::trial.active=false;
    return {df::trial,pulse?pair.pulse[action]:pair.held[action],pair.valid};
}
struct Nomination {float map,minimum;};
void nominate(const World& w,const Geometry& g,float initial,Nomination& best){
    const float score=estimate(g);
    if(score<best.map){best={score,std::min(initial,certified(w,g))};}
}
void advance_interval(World& w,int action,const Models& m){
    if(!chooser::accept(w,action))throw std::runtime_error("Invalid request");
    while(!w.fault&&!chooser::ready(w))chooser::advance(w,m.gait.data(),m.packed_motor.data(),larger_pond,4);
}
void prefix_to(Models& m,World& w,Net& actor,int target){
    float obs[chooser::inputs];
    while(!w.fault&&w.accepted_substeps<target){
        if(chooser::ready(w)&&!chooser::accept(w,greedy_action(actor,w,obs)))throw std::runtime_error("Prefix request rejected");
        chooser::advance(w,m.gait.data(),m.packed_motor.data(),larger_pond,4);
    }
    if(w.fault||int(w.accepted_substeps)!=target||!chooser::ready(w))throw std::runtime_error("Prefix mismatch");
}
void causal(Models& m,World w,const fs::path& dir){
    Net actor(chooser::actor_spec());actor.params()=m.policy;
    auto out=output(dir/"causal.csv","tick,action,pulse,baseline_mm,persistence_path_mm");
    for(int t:{1,3}){ prefix_to(m,w,actor,t*640);
        if(w.fault||!chooser::ready(w))throw std::runtime_error("Invalid saved fork");
        if(t==1||t==3){
            const auto start=original(w);const float initial=float(gap_mm(w)*.001);
            for(int a=0;a<15;++a)for(int p=0;p<(a%5==2?1:2);++p){
                const auto base=track(w,a,p),persistence=track(w,a,p,2);
                if(!base.valid||!persistence.valid)throw std::runtime_error("Unavailable forecast");
                Nomination control{estimate(start),initial},variant=control;
                for(int i=0;i<30;++i){
                    auto g=project(start,base.data,640*(i+1));
                    nominate(w,g,initial,control);
                    g.com=persistence.data.points[i].com;nominate(w,g,initial,variant);
                }
                if(std::abs(control.minimum-base.baseline)>1e-7||(control.minimum<=0)!=(base.baseline<=0))throw std::runtime_error("Nomination mismatch");
                out<<t<<','<<a<<','<<p<<','<<1000*base.baseline<<','<<1000*variant.minimum<<'\n';
            }
        }
        
    }
}
void inspect(Models& m,World w,const fs::path& dir){
    const std::string mode=std::getenv("MODE");
    if(mode=="causal"){causal(m,w,dir);return;}
    const int a=std::stoi(std::getenv("ACTION")),p=std::stoi(std::getenv("PULSE"));
    Net actor(chooser::actor_spec());actor.params()=m.policy;float obs[chooser::inputs];
    prefix_to(m,w,actor,640);
    if(w.fault||w.accepted_substeps!=640||!chooser::ready(w))throw std::runtime_error("Invalid prefix");
    if(mode=="grid"){
        const auto tr=track(w,a,p);if(!tr.valid)throw std::runtime_error("Invalid fork");
        const auto start=original(w);const float initial=float(gap_mm(w)*.001);
        auto out=output(dir/"grid.csv","spacing_s,nominated_mm,all_samples_min_mm,first_exact_warning_s");
        for(int stride:{640,320,160,80,40,8,1}){
            Nomination best{estimate(start),initial};float min_exact=initial;double first=-1;
            for(int n=stride;n<=19200;n+=stride){
                const auto g=project(start,tr.data,n);nominate(w,g,initial,best);
                const float exact=certified(w,g);min_exact=std::min(min_exact,exact);
                if(first<0&&exact<=0)first=n/800.;
            }
            if(stride==640&&std::abs(best.minimum-tr.baseline)>1e-7)throw std::runtime_error("Baseline mismatch");
            out<<stride/800.<<','<<1000*best.minimum<<','<<1000*min_exact<<','<<first<<'\n';
        }
        return;
    }
    const bool forks=mode=="fork";
    const int idx=forks?std::stoi(std::getenv("INDEX")):-1;
    auto out=output(dir/(forks?"alternatives.csv":"decisions.csv"),forks?
        "index,action,pulse,fault,steps,avg_speed_mm_s,guard_mm,predicted_mm":
        "index,elapsed_s,gap_mm,speed_mm_s,x_m,z_m,horizon_s,warning_mm");
    for(int i=0;!w.fault&&i<30;++i){
        const int command=p&&i?a/5*5+2:a;
        const int pulse=i?0:p;
        if(!forks){
            const auto start=original(w);const float initial=float(.001*gap_mm(w));
            const auto tr=track(w,command,pulse);
            Nomination best{estimate(start),initial};
            for(int j=1;j<=30;++j){
                if(tr.valid)nominate(w,project(start,tr.data,j*640),initial,best);
                out<<i<<','<<i*.8<<','<<gap_mm(w)<<','<<1000*physics::norm(velocity(w))<<','<<w.pose.com_m.x<<','<<w.pose.com_m.z<<','<<j*.8<<',';
                if(tr.valid)out<<1000*best.minimum;
                out<<'\n';
            }
        }else if(idx==i){
            int finishes=0;
            for(int b=0;b<15;++b)for(int k=0;k<(b%5==2?1:2);++k){
                auto actual=replay(w,b,k,m.gait,m.packed_motor);auto tr=track(w,b,k);
                if(actual.fault!=0&&actual.fault!=2)throw std::runtime_error("Invalid physical replay");
                auto prev=w.pose.com_m;double length=0;
                for(auto& x:actual.line){length+=1000*physics::norm(horizontal(x.com-prev));prev=x.com;}
                const double speed=actual.fault?0:length/24.;
                finishes+=!actual.fault&&speed>=6;
                out<<i<<','<<b<<','<<k<<','<<actual.fault<<','<<actual.steps<<',';
                if(!actual.fault)out<<speed;
                out<<','<<actual.guard<<',';
                if(tr.valid)out<<1000*tr.baseline;
                out<<'\n';
            }
            std::cout<<"safe_moving="<<finishes<<'\n';return;
        }
        advance_interval(w,command,m);
    }
    if(forks||w.fault!=2||int(w.accepted_substeps)-640+1!=std::stoi(std::getenv("STOP_STEP")))throw std::runtime_error("Stop mismatch");
}
}
int main(int argc,char** argv){try{return fresh::study(argc,argv);}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}


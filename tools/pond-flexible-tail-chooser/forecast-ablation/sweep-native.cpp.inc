namespace fresh {
void study_sweep(Models& m,World w,const fs::path& dir,uint32_t){
    Net actor(chooser::actor_spec());actor.params()=m.policy;
    auto rows=output(dir/"windows.csv","tick,action,pulse,valid,fault,steps,near_seconds,current_mm,body_mm,dense_mm,sweep_mm,period_s");
    while(!w.fault && w.accepted_substeps<=1920){
        if(chooser::ready(w)){
            const int tick=int(w.accepted_substeps/640);
            if(tick==1||tick==3){
                for(int a=0;a<15;++a)for(int pulse=0;pulse<(a%5==2?1:2);++pulse){
                    float bounds[2]{};bool valid=true;
                    for(int model=0;model<2;++model){
                        df::trial={};df::trial.active=true;df::trial.model=model;df::trial.action=a;df::trial.pulse=pulse;
                        const auto p=df::forecast(w.motor,larger_pond,true);df::trial.active=false;
                        valid=valid&&p.valid;bounds[model]=pulse?p.pulse[a]:p.held[a];
                    }
                    const auto actual=replay(w,a,pulse,m.gait,m.packed_motor);
                    rows<<tick<<','<<a<<','<<pulse<<','<<valid<<','<<actual.fault<<','<<actual.steps<<','<<actual.longest;
                    for(float bound:bounds){rows<<',';if(valid)rows<<bound*1000;}
                    rows<<",,,0\n"; // Extra fields are only populated by the independent forecast scorer.
                }
                if(tick==3)break;
            }
            float obs[chooser::inputs];
            if(!chooser::accept(w,greedy_action(actor,w,obs)))throw std::runtime_error("Prefix request");
        }
        chooser::advance(w,m.gait.data(),m.packed_motor.data(),larger_pond,4);
    }
    std::cout<<"prefix_substeps="<<w.accepted_substeps<<" fault="<<w.fault<<'\n';
}
}
int main(int argc,char** argv){try{return fresh::study(argc,argv);}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}

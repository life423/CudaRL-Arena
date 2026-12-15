void inspect(Models& m,World w,const fs::path& dir){
    const int idx=std::stoi(std::getenv("INDEX")), a=std::stoi(std::getenv("ACTION")), p=std::stoi(std::getenv("PULSE"));
    Net actor(chooser::actor_spec());actor.params()=m.policy;prefix_to(m,w,actor,640);
    for(int i=0;i<idx;++i)advance_interval(w,p&&i?a/5*5+2:a,m);
    if(w.fault||w.accepted_substeps!=(idx+1)*640)throw std::runtime_error("Invalid decision");
    auto out=output(dir/"rank.csv","action,pulse,horizon_s,predicted_mm");
    auto coords=output(dir/"original-path.csv","step_from_fork,x_m,z_m");
    auto start=original(w);const float initial=float(.001*gap_mm(w));
    for(int b=0;b<15;++b)for(int k=0;k<(b%5==2?1:2);++k){
        auto tr=track(w,b,k);if(!tr.valid)throw std::runtime_error("Missing forecast");
        Nomination best{estimate(start),initial};
        for(int j=1;j<=30;++j){
            nominate(w,project(start,tr.data,j*640),initial,best);
            out<<b<<','<<k<<','<<j*.8<<','<<1000*best.minimum<<'\n';
        }
        if(b==(p&&idx?a/5*5+2:a)&&k==(idx?0:p)){
            const int last=std::stoi(std::getenv("STOP_STEP"));
            for(int n=idx*640+1;n<=last;++n){
                if(n%640&&n!=last)continue;
                auto g=project(start,tr.data,n-idx*640);
                coords<<n<<','<<g.com.x<<','<<g.com.z<<'\n';
            }
        }
    }
}
}
int main(int argc,char** argv){try{return fresh::study(argc,argv);}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}

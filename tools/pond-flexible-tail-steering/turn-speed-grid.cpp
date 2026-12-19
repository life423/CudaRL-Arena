// Supplemental speed-by-rate comparison using the unchanged native rate tests.
// The original qualification suite and its pass criteria stay separate.
#define main steering_original_evaluator_main
#include "evaluate.cpp"
#undef main
int main(int argc,char** argv)try{
    if(argc!=5)throw std::runtime_error("expected gait actor turn-starts new-output");
    const auto gait=tail::read_navigation_weights(argv[1],tail::NavigationMode::Gait);
    const auto model=tail::steering::read_model(argv[2]);
    const auto turns=tail::read_navigation_worlds(argv[3]);
    if((model.study!=tail::steering::Study::RateResponse && model.study!=tail::steering::Study::SpeedError &&
        model.study!=tail::steering::Study::Split)||
       model.material!=tail::Material::Baseline||
       turns.size()<3||fs::exists(argv[4]))throw std::runtime_error("Wrong model, fixtures or existing evidence");
    const auto deadline=Clock::now()+std::chrono::seconds(17);
    std::vector<ProbeJob> jobs;
    for(int phase=0;phase<2;phase++)for(int rate:{-8,-4,-2,2,4,8})for(float speed:{.006f,.008f,.012f})
        jobs.push_back({"grid",ProbeKind::Rate,phase*2,rate>0?1:-1,speed,float(rate),850});
    std::vector<ProbeResult> results(jobs.size());
    std::atomic<size_t> next{0};
    std::vector<std::thread> workers;
    // No stroke comparison here. Only native kinematics and motion_pass are read.
    for(int t=0;t<12;++t)workers.emplace_back([&]{
        for(size_t i=next++;i<jobs.size();i=next++)
            results[i]=run_probe(jobs[i],gait,model,turns,{},Result{},{},deadline);
    });
    for(auto& t:workers)t.join();
    std::ofstream out(argv[4]);out.exceptions(std::ios::failbit|std::ios::badbit);
    out<<std::setprecision(11)<<"phase,request,rate,actual_rate,lag_deg,projected,mean_speed,speed_mae,peak_speed,within20,samples,mean_after_release,motion,tilt,depth_mm,min_gap_mm,fault\n";
    for(size_t i=0;i<jobs.size();i++){
        const auto& j=jobs[i];const auto& p=results[i];const auto& a=p.physical;
        if(a.fault||a.controls!=850||p.windows.size()!=1||a.accepted!=13600)
            throw std::runtime_error("Incomplete supplemental turn "+std::to_string(i)+" fault "+std::to_string(a.fault));
        const auto& w=p.windows.front();
        double sum=0,err=0,peak=0,released=0;int n=0,hit=0,nr=0;
        const int req=int(std::lround(j.speed*1000));
        for(const auto& row:a.trace){
            const double speed=row.rolling_speed_mm_s;
            if(row.control>650&&row.control<=750){
                ++n;sum+=speed;peak=std::max(peak,speed);err+=std::abs(speed-req);
                if(std::abs(speed-req)<=req*.2)++hit;
            }
            if(row.control>752){++nr;released+=speed;}
        }
        if(n!=25||!nr||!std::isfinite(err)||!std::isfinite(w.measured_rate_deg_s))throw std::runtime_error("Bad sample");
        out<<j.start_index/2<<','<<req<<','<<j.rate_deg_s<<','<<w.measured_rate_deg_s<<','<<w.error_deg<<','
           <<w.projected_mm_s<<','<<sum/n<<','<<err/n<<','<<peak<<','<<hit<<','<<n<<','<<released/nr<<','
           <<w.motion_pass<<','<<a.peak_tilt<<','<<a.peak_depth_mm<<','<<a.minimum_clearance_mm<<','<<a.fault<<'\n';
    }
    return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}

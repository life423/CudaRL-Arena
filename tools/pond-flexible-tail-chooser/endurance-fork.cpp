// The runner includes this code in a temporary, instrumented copy of rate-evaluate.cpp.
namespace fork_test {
using Cells=std::set<Cell>;
struct Result {bool pass; std::string row;};
Result branch(const State& x,int a,const Models& m,const Cells& reachable,const fs::path& out){
    Probe p(x,a); test=&p;
    const auto r=run_case(endurance.front(),1800,0,m,reachable,out,Clock::now()+std::chrono::seconds(30),{},false);
    test=nullptr;
    if((r.fault!=0 && r.fault!=2 && r.fault!=4 && r.fault!=5)||r.outcome=="runtime_limit"||
       r.attempted-x.row.attempted!=p.queries || !p.choices || (r.fault==0 && r.accepted!=1440000))
        throw std::runtime_error("Invalid branch or timeout");
    if(a==x.original && (r.accepted!=1208796||r.fault!=2||r.visited.size()!=215||r.max_stall_controls!=266))
        throw std::runtime_error("Factual suffix drift");
    const bool pass=r.pass && r.max_stall_controls<=407 && p.minGap>0;
    const double seconds=double(x.row.accepted)/samples_per_second;
    const auto file=std::to_string(x.row.complete_controls)+"-"+std::to_string(a)+".csv";
    std::ofstream track(out/"paths"/file);track.exceptions(std::ios::badbit|std::ios::failbit);
    track<<"control,time_s,x_m,z_m,clearance_mm,com_speed_mm_s,greedy,issued,cells,fault\n"<<p.path.str();
    track.close();
    std::ostringstream line;
    line<<std::setprecision(12)<<x.row.complete_controls<<','<<seconds<<','<<1510.995-seconds<<','
        <<1000.*x.gap<<','<<1000.*physics::norm(x.world.pose.com_velocity_m_s)<<','
        <<x.original<<','<<a<<','<<(a<5?6:a<10?8:12)<<','<<chooser::action_rate_deg_s(a)<<','
        <<p.next<<',';
    if(p.next!=-1)line<<p.immediate<<','<<p.speedAfter;else line<<',';
    line<<','<<p.choices-1<<','<<r.fault<<','<<r.accepted/800.<<','<<int(r.pass)<<','<<int(pass)<<','
        <<p.minGap*1000.<<','<<seconds+p.closest/800.<<','<<r.max_stall_controls<<','<<r.visited.size()<<','
        <<r.accepted<<','<<r.attempted<<','<<1000.*p.minShore<<','<<file<<'\n';
    return {pass,line.str()};
}
std::string bytes(const fs::path& p){
    std::ifstream f(p,std::ios::binary);
    if(!f)throw std::runtime_error("Missing reference trace");
    return std::string(std::istreambuf_iterator<char>(f),{});
}
int run(const Models& models,const fs::path& out,const fs::path& reference){
    if(!fs::create_directory(out))throw std::runtime_error("Output exists");
    fs::create_directory(out/"traces");fs::create_directory(out/"paths");
    auto reachable=reachable_cells(models.starts.front());
    const auto row=run_case(endurance.front(),1800,0,models,reachable,out,Clock::now()+std::chrono::seconds(35));
    if(row.accepted!=1208796||row.fault!=2||row.visited.size()!=215||states.size()!=51||
       bytes(out/"traces/endurance_godot_rest.csv")!=bytes(reference))
        throw std::runtime_error("Original full native trace did not match");
    std::cout<<"Verified original stop, complete trace byte-identical. "<<states.size()<<" decision states."<<std::endl;
    std::ofstream scores(out/"branches.csv");scores.exceptions(std::ios::badbit|std::ios::failbit);
    scores<<"control,cue_s,lead_s,gap_mm,actual_mm_s,original,action,request_mm_s,rate_deg_s,handback_action,handback_gap_mm,handback_speed_mm_s,autonomous_decisions,fault,end_s,motion_pass,pass,min_after_mm,min_at_s,max_stall_controls,cells,accepted,attempted,min_shore_mm,trace\n";
    bool straighten=false,reverse=false,slow=false;
    for(auto it=states.rbegin();it!=states.rend();++it){
        const auto& x=*it;
        if(x.original!=10||x.row.complete_controls!=final_control-stride*int(it-states.rbegin()))
            throw std::runtime_error("Unexpected recorded approach");
        std::vector<std::future<Result>> tasks;
        for(int a=0;a<15;++a)tasks.push_back(std::async(std::launch::async,[&,a]{return branch(x,a,models,reachable,out);}));
        std::cout<<x.row.complete_controls/50.<<" s, finishers";
        for(int a=0;a<15;++a){
            const auto result=tasks[a].get();scores<<result.row;
            if(!result.pass)continue;
            std::cout<<" "<<a;
            straighten|=a==12;reverse|=a==13||a==14;slow|=a==0||a==5;
        }
        scores.flush();std::cout<<std::endl;
        // All later decisions, including every combined alternative, have been exhausted.
        if(straighten&&reverse&&slow)break;
    }
    return 0;
}
} // namespace fork_test

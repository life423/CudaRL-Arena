#include "novel-water-forks.h"
#include <chrono>
#include <map>

void check(bool ok,const std::string& msg){if(!ok)throw std::runtime_error(msg);}
using Net=cudarl::nn::CpuMlp<float>;
struct Model {
    sp::CpuActor actor;
    Net critic{{{D,32,1},{cudarl::nn::Activation::Tanh,cudarl::nn::Activation::Identity}}};
    Model(const fs::path& folder,int batch,uint64_t motor):actor(sp::load(
        (folder/("actor-"+std::to_string(4*batch)+".bin")).string(),motor,
        ft::distant_map::identity,ft::dual_forecast::identity)){
        const auto file=batch?folder/("optimizer-"+std::to_string(4*batch)+".bin"):folder.parent_path()/"optimizer-2.bin";
        const auto raw=cp::read(file.string());cp::Reader r{raw};
        const auto actor_hash=cp::checksum(cp::read((folder/("actor-"+std::to_string(4*batch)+".bin")).string()));
        check(r.value<unsigned>()==(batch?0x31524353u:sp::magic)&&r.value<unsigned>()==1&&r.value<uint64_t>()==actor_hash,"Actor binding");
        if(batch){
            check(r.value<uint64_t>()==cp::checksum(cp::read((folder/("batch-"+std::to_string(batch))/"worlds.bin").string())),"World binding");
            check(r.value<int>()==13+batch&&r.value<int>()==4,"Update/pass mismatch");
        } else check(r.value<int>()==2,"Parent mismatch");
        check(r.value<unsigned>()==seed&&r.value<float>()==gamma_&&r.value<float>()==lambda_&&r.value<float>()==2.f,"PPO binding");
        auto value=r.array<float>(2145);
        check(value.size()==2145,"Critic count");
        critic.params()=std::move(value);
    }
    float predict(const Observation& o,float* lp){
        for(float v:o.x)check(std::isfinite(v),"Invalid observation");
        actor.forward(o.x,1);critic.forward(o.x,1);
        float z[M];for(int a=0;a<M;++a)z[a]=2*actor.output()[a];
        rl::log_softmax(z,M,lp);
        check(std::isfinite(critic.output()[0]),"Invalid critic");
        return critic.output()[0];
    }
};
struct Stored {
    int action,greedy,hits;float p,r,adv,probes[6];
    bool selected()const{return (probes[1]>std::max(probes[0],probes[2]))||(probes[4]>std::max(probes[3],probes[5]));}
};
struct Row {
    int batch,lane,slot;
    int draw()const{return 312+batch*T+slot;}
};
struct Sequence{
    float r[T]{},v[T+1]{},done[T]{};
    float gae(int length,int index=0)const{
        float a[T],target[T],zeros[T]{};
        rl::gae_one_env(length,1,0,r,v,done,zeros,zeros,v+length,gamma_,lambda_,a,target);
        return a[index];
    }
};
struct Fork {Row key;World w;int turn,cell80,cell240,eligible;float pStraight,pTurn,loggedAdv;};
struct Factual {Row key;Stored stored[T];World w;Sequence seq;};
// Version-4 carrier contains 1024 complete worlds, then counts and episode clocks.
// The inactive network in that envelope is never used for inference.
std::vector<Factual> read_inputs(const fs::path& training){
    std::vector<Factual> result;
    for(int b=0;b<4;b++){
        auto dir=training/("batch-"+std::to_string(b+1));
        auto raw=cp::read((training/(b?"batch-"+std::to_string(b):"history-7")/"worlds.bin").string());
        constexpr size_t bytes=4120;
        cp::Reader reader{raw};check(reader.value<unsigned>()==0x52435446&&reader.value<unsigned>()==4,"World version");
        reader.array<char>(128);
        check(reader.value<int>()==W&&reader.value<int>()==T,"World count");
        reader.position+=6*sizeof(int);
        check(reader.value<unsigned>()==bytes&&reader.value<unsigned>()==136,"Lane ABI");
        reader.position=raw.size()-3*sizeof(uint64_t)-W*(bytes+136+32);
        check(reader.value<uint64_t>()==W,"Lane array");
        const auto pos=reader.position;
        std::ifstream file(dir/"signal.csv");std::string s;
        std::getline(file,s);std::vector<Factual> all(W);
        for(int t=0;t<T;++t)for(int i=0;i<W;++i){
            std::getline(file,s);std::replace(s.begin(),s.end(),',',' ');std::istringstream line(s);
            auto& x=all[i].stored[t];int lane,tick,depth,done,trunc;float norm,here;std::string group;
            line>>lane>>tick>>group>>depth>>x.action>>x.greedy>>x.p>>x.r>>x.adv>>norm>>done>>trunc;
            for(float& p:x.probes)line>>p;
            line>>here>>x.hits;
            check(line&&lane==i&&tick==t&&trunc==0,"Corrupt signals");
            all[i].seq.done[t]=float(done);
        }
        for(int i=0;i<W;++i){
            auto& entry=all[i];
            if(!std::any_of(entry.stored,entry.stored+T,[](const Stored& s){return s.selected();}))continue;
            check(std::count(entry.seq.done,entry.seq.done+T,1.f)==0,"Selected lane has a terminal");
            reader.position=pos+bytes*i;
            entry.w=reader.value<World>();reader.value<uint32_t>();
            check(!reader.value<bool>()&&rc::ready(entry.w),"Missing initial state");
            entry.key={b,i,0};result.push_back(entry);
        }
    }
    check(result.size()==704,"Unexpected number of selected lanes");return result;
}
float err(float x,float y){check(std::isfinite(x)&&std::isfinite(y),"Non-finite comparison");return std::abs(x-y);}
void validate(const Result& r){
    check(r.fault==0||r.fault==2||r.fault==4||r.fault==5,"Invalid physical state");
    check(r.fault||r.ticks==40,"Missing controls");
    check(err(r.reward,r.transport+r.stall+r.visit+r.stop+r.regional+r.tangent)<.00001f,"Reward components");
}
std::vector<Fork> recover(std::vector<Factual>& src,std::vector<Model>& nets,const fs::path& out){
    const size_t n=src.size();
    std::vector<World> w;for(auto& e:src)w.push_back(e.w);
    reset_states(w);std::vector<Request> commands(n);std::vector<Result> score;
    std::vector<Observation> obs;std::vector<Fork> forks;
    float reward_error=0,prob_error=0,adv_error=0,probe_error=0;int different=0,greedy=0;
    for(int t=0;t<=T;t++){
        observe(obs);read_states(w);
        for(int i=0;i<n;++i){
            auto& e=src[i];const auto& x=obs[i];float lp[M];
            e.seq.v[t]=nets[e.key.batch].predict(x,lp);
            if(t==T)continue;
            auto key=e.key;key.slot=t;
            const auto& sample=e.stored[t];
            auto action=rl::sample_action(lp,M,cudarl::rng::uniform(seed,key.draw(),key.lane),false);
            int best=int(std::max_element(lp,lp+M)-lp);
            different+=action!=sample.action;greedy+=best!=sample.greedy;
            float p=std::exp(lp[2])+std::exp(lp[7])+std::exp(lp[12]);
            prob_error=std::max(prob_error,err(p,sample.p));
            for(int j=0;j<6;++j)probe_error=std::max(probe_error,err(x.x[j+18],sample.probes[j]));
            if(sample.selected()){
                int mask=0;
                for(int j=0;j<=3;j+=3)if(x.x[19+j]==1.f&&x.x[18+j]<1&&x.x[20+j]<1){
                    int cell=j?x.cell240:x.cell80;
                    check(cell>=0&&!ft::chooser::seen(w[i],cell),"Cell already visited");mask|=j?2:1;
                }
                check(best==sample.greedy&&best/5==2&&best%5!=2,"Wrong preferred turn");
                forks.push_back({key,w[i],best,x.cell80,x.cell240,mask,std::exp(lp[12]),std::exp(lp[best]),sample.adv});
            }
            commands[i]={sample.action,key.lane};
        }
        if(t==T)break;
        ::advance(commands,score);
        for(int i=0;i<n;++i){
            validate(score[i]);auto& e=src[i];
            check(!score[i].fault,"Factual clearance mismatch");
            e.seq.r[t]=score[i].reward;
            reward_error=std::max(reward_error,err(e.seq.r[t],e.stored[t].r));
            check(score[i].hits==e.stored[t].hits,"Regional credit mismatch");
        }
    }
    for(const auto& e:src)for(int t=0;t<T;++t)
        adv_error=std::max(adv_error,err(e.seq.gae(T,t),e.stored[t].adv));
    std::ofstream f(out/"validation.csv");
    f<<"streams,rows,selected,changed_draws,changed_argmax,max_p_error,max_probe_error,max_reward_error,max_adv_error\n"
        <<n<<','<<n*T<<','<<forks.size()<<','<<different<<','<<greedy<<','<<prob_error<<','<<probe_error<<','<<reward_error<<','<<adv_error<<std::endl;
    std::cout<<"Factual checks "<<n*T<<" rows, "<<forks.size()<<" forks. Draw and top mismatches "<<different<<", "<<greedy
        <<", max probability/probe/reward/advantage errors "<<prob_error<<" "<<probe_error<<" "<<reward_error<<" "<<adv_error<<std::endl;
    check(forks.size()==2134&&different==0&&greedy==0&&prob_error<1.e-5f&&probe_error<1.e-5f&&reward_error<1.e-5f&&adv_error<.0001f,"Factual validation failed");
    return forks;
}
struct Outcome {
    Sequence seq;
    float total=0,discounted=0,transport=0,visit=0,stall=0,stop=0,regional=0,tangent=0;
    float turn=0,travel=0,first_turn=0,first_travel=0;
    int slow=0,cells=0,fault=0;
};
void compare(const std::vector<Fork>& forks,std::vector<Model>& nets,const fs::path& out,int stream){
    std::vector<World> worlds;
    for(const auto& a:forks)for(int i=0;i<2;++i)worlds.push_back(a.w);
    reset_states(worlds);
    const int n=int(worlds.size());std::vector<Request> commands(n);
    std::vector<Result> results;std::vector<Observation> obs;
    std::vector<Outcome> z(n);
    for(int t=0;t<=T;++t){
        observe(obs);
        for(int i=0;i<n;++i){
            auto& a=forks[i/2];auto& v=z[i];const auto key=a.key;
            if(v.fault)continue;
            float lp[M];v.seq.v[t]=nets[key.batch].predict(obs[i],lp);
            if(t==T)continue;
            const float u=cudarl::rng::uniform(seed+stream*1009u,key.draw()+t,key.lane);
            commands[i]={t?rl::sample_action(lp,M,u,stream<0):(i%2?12:a.turn),key.lane};
        }
        if(t==T)break;
        ::advance(commands,results);
        float weight=std::pow(gamma_,t);
        for(int i=0;i<n;++i){
            auto& v=z[i];if(v.fault)continue;
            const auto& r=results[i];validate(r);
            v.fault=r.fault;v.seq.done[t]=r.fault?1.f:0.f;
            v.seq.r[t]=r.reward;v.total+=r.reward;v.discounted+=weight*r.reward;
            v.transport+=weight*r.transport;v.visit+=weight*r.visit;v.stall+=weight*r.stall;
            v.stop+=weight*r.stop;v.regional+=weight*r.regional;v.tangent+=weight*r.tangent;
            v.slow+=r.slow;v.travel+=r.travel;v.turn+=r.turn;v.cells+=r.cells;
            if(!t){v.first_turn=r.turn;v.first_travel=r.travel;}
        }
    }
    read_states(worlds);
    const auto name=stream<0?"greedy":"sample-"+std::to_string(stream);
    std::ofstream file(out/(name+".csv"));file.exceptions(std::ios::failbit|std::ios::badbit);
    file<<"batch,lane,slot,depth,mask,previous,greedy,action,p_action,logged_adv,V,immediate,first_turn,first_mm,total,discounted,transport,visit,regional,tangent,stall,stop,cells,hit80,hit240,slow_s,path_mm,turn,stop_code,cut_steps,cut_discounted,cut_value,cut_gae,final_value,gae24,bootstrapped\n"<<std::setprecision(10);
    const int depths[]={80,75,72};
    for(int i=0;i<n;++i){
        auto& v=z[i];auto& a=forks[i/2];const auto& w=worlds[i];
        auto key=a.key;const int cut=T-key.slot;
        float truncated=0;for(int t=cut-1;t>=0;--t)truncated=v.seq.r[t]+gamma_*truncated;
        if(i%2)check(v.seq.v[0]==z[i-1].seq.v[0],"Entry mismatch");
        check(w.visits-a.w.visits==v.cells,"Coverage error");
        file<<key.batch+1<<','<<key.lane<<','<<key.slot<<','<<depths[key.lane/2%3]<<','<<a.eligible<<','
            <<a.w.last_action<<','<<a.turn<<','<<(i%2?12:a.turn)<<','<<(i%2?a.pStraight:a.pTurn)<<','
            <<a.loggedAdv<<','<<v.seq.v[0]<<','<<v.seq.r[0]<<','<<v.first_turn<<','<<v.first_travel<<','
            <<v.total<<','<<v.discounted<<','<<v.transport<<','<<v.visit<<','<<v.regional<<','<<v.tangent<<','<<v.stall<<','<<v.stop<<','
            <<v.cells<<','<<int((a.eligible&1)&&ft::chooser::seen(w,a.cell80))<<','<<int((a.eligible&2)&&ft::chooser::seen(w,a.cell240))<<','
            <<v.slow*.02<<','<<v.travel<<','<<v.turn<<','<<v.fault<<','<<cut<<','<<truncated<<','<<v.seq.v[cut]<<','<<v.seq.gae(cut)<<','
            <<v.seq.v[T]<<','<<v.seq.gae(T)<<','<<v.discounted+std::pow(gamma_,T)*v.seq.v[T]<<'\n';
    }
    file.close();std::cout<<name<<" completed "<<n<<" branches"<<std::endl;
}
int main(int argc,char** argv)try{
    check(argc==5,"Expected gait, frozen motor, study/data and unused output directory");
    const fs::path out=argv[4],training=fs::path(argv[3])/"training";
    check(fs::create_directory(out),"Will not overwrite results");
    const auto gait=ft::read_navigation_weights(argv[1],ft::NavigationMode::Gait);
    auto motor=ft::steering::read_model(argv[2]);auto packed=motor.weights;
    packed.insert(packed.end(),motor.frozen_skip.begin(),motor.frozen_skip.end());
    std::vector<Model> nets;for(int i=0;i<4;i++)nets.emplace_back(training,i,cp::checksum(cp::read(argv[2])));
    auto src=read_inputs(training);
    init(gait,packed,4268);
    auto forks=recover(src,nets,out);
    for(int stream:{0,1,2,-1})compare(forks,nets,out,stream);
    std::cout<<"Frozen replay complete, zero optimizer updates."<<std::endl;
    return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<std::endl;return 1;}

namespace fresh {
struct Event {int step,sign;};
std::vector<Event> extrema(const std::vector<float>& rates){
    std::vector<Event> out;
    int direction=0,candidate=-1,pending=0;
    for(int i=1;i<int(rates.size());++i){
        const float v=rates[i],before=rates[i-1];
        if(before<=0&&v>0){candidate=i;pending=1;}
        if(before>=0&&v<0){candidate=i;pending=-1;}
        const int sign=v>.02f?1:v<-.02f?-1:0;
        if(sign){
            if(direction==-sign&&pending==sign)out.push_back({candidate,sign});
            direction=sign;
        }
    }
    return out;
}
double sync_fraction(const std::vector<Event>& events,int n,double negative){
    const auto after=std::upper_bound(events.begin(),events.end(),n,[](int step,const Event& e){return step<e.step;});
    if(after==events.begin())throw std::runtime_error("No start crossing");
    const auto& from=after[-1];
    if(after==events.end()&&after-events.begin()<3)throw std::runtime_error("Missing reference half-cycle");
    const int length=after!=events.end()?after->step-from.step:after[-2].step-after[-3].step;
    const double portion=double(n-from.step)/length;
    const double x=from.sign==1?negative*portion:negative+(1-negative)*portion;
    return x-std::floor(x);
}
Shape at_phase(const Shape& init,const Beat& b,const Phase& phase,double fraction){
    const size_t n=b.frames.size();
    const double pos=fraction*n;
    const size_t k=size_t(pos)%n;const float blend=float(pos-std::floor(pos));
    Shape result;
    for(int j=0;j<points;++j){
        const auto offset=b.frames[k].offset[j]*(1-blend)+b.frames[(k+1)%n].offset[j]*blend;
        result[j]=init[j]+rotate(offset-b.frames[phase.index].offset[j],phase.orientation);
    }
    return result;
}
double diff_deg(V a,V b){
    return remainder(atan2(-a.z,a.x)-atan2(-b.z,b.x),2.*tail::pi)*180./tail::pi;
}
void diagnose(Models& m,World w,const fs::path& dir){
    const int action=std::stoi(std::getenv("DIAG_ACTION"));
    Net actor(chooser::actor_spec());actor.params()=m.policy;
    while(w.accepted_substeps<1920&&!w.fault){
        if(chooser::ready(w)){float obs[chooser::inputs];if(!chooser::accept(w,greedy_action(actor,w,obs)))throw std::runtime_error("Prefix request");}
        chooser::advance(w,m.gait.data(),m.packed_motor.data(),larger_pond,4);
    }
    if(!chooser::ready(w)||w.accepted_substeps!=1920||w.fault||action%5!=3)throw std::runtime_error("Fork mismatch");
    const auto beat=read_beat("assets/research-evidence/pond-flexible-tail-sweep-v1/qualified/calibration/beat.txt");
    const auto phase=match(w,beat);const auto init=shape(w);
    std::vector<float> template_rates;for(const auto& b:beat.frames)template_rates.push_back(b.rate);
    const auto te=extrema(template_rates);
    if(te.size()!=1||te[0].sign!=-1)throw std::runtime_error("Ambiguous template beat");
    samples.clear();tail::inspect_pose=capture;
    const auto r=replay(w,action,false,m.gait,m.packed_motor);tail::inspect_pose=nullptr;
    const int stop=int(samples.size());
    if(r.fault!=2||r.steps!=std::stoi(std::getenv("DIAG_STEPS"))||stop!=r.steps+1)throw std::runtime_error("Stop mismatch");
    std::vector<float> rates{w.motor.navigation.motion.body.velocity[6]};
    for(int n=0;n<r.steps;++n)rates.push_back(samples[n].body.velocity[6]);
    const auto events=extrema(rates);
    std::vector<int> positive;
    for(const auto& e:events)if(e.sign==1)positive.push_back(e.step);
    if(positive.size()<2)throw std::runtime_error("No complete beat");
    const int first=positive[positive.size()-2],last=positive.back();
    auto rows=output(dir/"paired.csv","step,time_s,beat_start,beat_end,extrapolated,clock_phase,matched_phase,actual_mm,clock_mm,sync_mm,actual_guard_mm,sync_guard_mm,actual_link,sync_link");
    auto links=output(dir/"links.csv","step,link,clock_angle_error_deg,sync_angle_error_deg,clock_endpoint_error_mm,sync_endpoint_error_mm,actual_length_mm,sync_length_mm");
    for(int n=first;n<=stop;++n){
        if(n%40&&n!=first&&n!=last&&n!=stop)continue;
        const auto& a=samples[n-1];const float t=n%40?n/800.f:(n/40)*.05f;
        const double frac=sync_fraction(events,n,double(te[0].step)/beat.frames.size());
        float error=0;
        const auto oriented=[&](const Shape& offset){
            return forecast_pose(w,use_orientation(offset,a.body.orientation,error),a.shape.com_m,0);
        };
        const auto timed=oriented(prediction_shape(init,beat,phase,t));
        const auto synced=oriented(at_phase(init,beat,phase,frac));
        const auto truth=measure(a),base=measure(timed),corrected=measure(synced);
        const double raw=double(phase.index)/beat.frames.size()+t/phase.period;
        rows<<n<<','<<n/800.<<','<<(n==first)<<','<<(n==last)<<','<<(n>events.back().step)<<','<<raw-floor(raw)<<','<<frac<<','<<truth.tail_mm<<','<<base.tail_mm<<','<<corrected.tail_mm<<','<<truth.guard_mm<<','<<corrected.guard_mm<<','<<truth.link<<','<<corrected.link<<'\n';
        for(int k=0;k<tail::stations;++k){
            const auto edge=[&](const Pose& p){return p.shape.spine_m[k+1]-p.shape.spine_m[k];};
            const auto rel=[&](const Pose& p){return p.shape.spine_m[k+1]-p.shape.spine_m[0];};
            links<<n<<','<<k<<','<<diff_deg(edge(timed),edge(a))<<','<<diff_deg(edge(synced),edge(a))<<','<<1000*physics::norm(rel(timed)-rel(a))<<','<<1000*physics::norm(rel(synced)-rel(a))<<','<<1000*physics::norm(edge(a))<<','<<1000*physics::norm(edge(synced))<<'\n';
        }
    }
    std::cout<<"accepted="<<r.steps<<" first_rejected="<<stop<<" complete_beat="<<first<<".."<<last<<" last_extremum="<<events.back().step<<'\n';
}
}
int main(int argc,char** argv){try{return fresh::study(argc,argv);}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}

#pragma once

// Offline experiment only. Each intervention forks the entire pre-decision world.
namespace tangent_release {
constexpr int horizon_decisions=20;
constexpr float discount=.994f;

double gap(const chooser::World& w) {
    return tail::shoreline_clearance_m(larger_pond,w.motor.navigation.motion.body,w.pose);
}

// Independent reconstruction of the collector's tangent-lesson reward.
float tangent_credit(V entry,V end,float seconds) {
    const auto bed=cudarl::pond_geometry_v1::sample(larger_pond,.5*(entry.x+end.x),.5*(entry.z+end.z));
    const float slope=hypotf(float(bed.normal.x),float(bed.normal.z));
    const auto delta=end-entry;
    const float distance=hypotf(delta.x,delta.z);
    if(!bed.valid || slope<=1.e-4f || seconds<=0 || distance<.006f*seconds)return 0;
    const float along=fabsf((delta.x*float(bed.normal.z)-delta.z*float(bed.normal.x))/slope);
    const float alignment=physics::clamp((along/distance-.85f)/.15f,0.f,1.f);
    return .16f*seconds*alignment*fminf(1.f,along/(.008f*seconds));
}

void compare(const chooser::World& saved,int first_greedy,const Models& m,const fs::path& output,
             const std::string& name,Clock::time_point deadline) {
    if(m.distant_feedback!=6 || !chooser::ready(saved) || !(gap(saved)>0 && gap(saved)<=tail::near_shore_m) ||
       chooser::action_rate_deg_s(first_greedy)*chooser::action_rate_deg_s(saved.last_action)<=0)
        throw std::runtime_error("Release fixture is outside the declared moving-turn stratum");
    cudarl::checkpoint::Writer snapshot;
    snapshot.value<uint32_t>(1);
    snapshot.value(saved);
    cudarl::checkpoint::write_atomic((output/(name+"-fork.bin")).u8string(),snapshot.data);
    cudarl::nn::CpuMlp<float> actor(chooser::actor_spec());
    cudarl::nn::CpuMlp<float> critic({{chooser::inputs,32,1},
        {cudarl::nn::Activation::Tanh,cudarl::nn::Activation::Identity}});
    actor.params()=m.policy;
    critic.params()=m.fork_critic;
    std::ofstream trace(output/(name+"-forks.csv"));
    trace.exceptions(std::ios::failbit|std::ios::badbit);
    trace<<std::setprecision(12)<<"forced_decisions,step,greedy,action,p_straight,V_pre,V_post,base,regional,tangent,discounted_return,bootstrap,"
         <<"gap_pre_mm,gap_post_mm,whole_decision_near,controls,substeps,post_x,post_y,post_z,requested_mm_s,actual_mm_s,fault\n";
    const int straight=(first_greedy/chooser::rate_count)*chooser::rate_count+chooser::rate_count/2;
    for(int forced:{0,1,3}) {
        auto w=saved;
        double factor=1,earned=0;
        for(int step=0;step<horizon_decisions && !w.fault;++step) {
            if(Clock::now()>=deadline)throw std::runtime_error("Release diagnostic deadline");
            float input[chooser::inputs];
            chooser::observe(w,larger_pond,input,m.distant_feedback);
            actor.forward(input,1);
            critic.forward(input,1);
            const float value=critic.output()[0];
            const float* logits=actor.output();
            const int greedy=int(std::max_element(logits,logits+chooser::actions)-logits);
            if(!step && greedy!=first_greedy)throw std::runtime_error("Fork policy diverged before intervention");
            double total=0,straight_mass=0;
            for(int a=0;a<chooser::actions;++a) {
                const double mass=std::exp(double(logits[a]-logits[greedy]));
                total+=mass;
                if(chooser::action_rate_deg_s(a)==0)straight_mass+=mass;
            }
            const int action=step<forced?straight:greedy;
            const int previous_visits=w.visits;
            const auto entry=w.pose.com_m;
            const double pre_gap=gap(w);
            const bool in_band=pre_gap>0 && pre_gap<=tail::near_shore_m;
            if(!chooser::accept(w,action))throw std::runtime_error("Release action unavailable");
            const auto r=chooser::advance(w,m.gait.data(),m.packed_motor.data(),larger_pond,chooser::decision_controls,in_band);
            if((r.fault && r.fault!=chooser::Clearance) || (!r.fault && r.controls!=chooser::decision_controls))
                throw std::runtime_error("Invalid physical continuation in release diagnostic");
            const auto end=w.pose.com_m;
            const bool near=in_band && r.stayed_near && !r.fault;
            const float tangent=near?tangent_credit(entry,end,r.controls*tail::motor_control_s):0;
            const float regional=r.fault?0:tail::regional::reward_per_region*tail::regional::new_regions(w,previous_visits);
            earned+=factor*(r.reward+tangent+regional);
            factor*=discount;
            float next_value=0;
            if(!r.fault) {
                chooser::observe(w,larger_pond,input,m.distant_feedback);
                critic.forward(input,1);
                next_value=critic.output()[0];
            }
            if(!std::isfinite(earned+value+next_value+total))throw std::runtime_error("Nonfinite fork result");
            trace<<forced<<','<<step<<','<<greedy<<','<<action<<','<<straight_mass/total<<','<<value<<','<<next_value<<','
                 <<r.reward<<','<<regional<<','<<tangent<<','<<earned<<','<<factor*next_value<<','<<1000*pre_gap<<','
                 <<1000*gap(w)<<','<<near<<','<<r.controls<<','<<r.attempted_substeps<<','<<end.x<<','<<end.y<<','<<end.z<<','
                 <<1000*w.config.target_speed_m_s<<','<<1000*physics::norm(legacy::horizontal(w.pose.com_velocity_m_s))<<','<<r.fault<<'\n';
        }
    }
}
} // namespace tangent_release

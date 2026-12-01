#pragma once

// Read-only scoring of the actual stochastic policy on the observations that
// entered PPO. State groupings here never reach the collector or reward.
void score_request_learning(const fs::path& output,Rollout& roll,nn::GpuMlp& actor,int update,cudaStream_t stream){
    static_assert(decisions==24 && actions==15 && channels==65);
    CUDA_CHECK_THROW(cudaStreamSynchronize(stream));
    std::vector<float> obs(rows*channels),before(rows*actions),old_lp(rows),adv(rows);
    std::vector<int> choices(rows);
    std::vector<ManeuverDecision> info(rows);
    roll.obs.copy_to_host(obs.data(),obs.size());roll.logits.copy_to_host(before.data(),before.size());
    roll.old_logp.copy_to_host(old_lp.data(),rows);roll.action.copy_to_host(choices.data(),rows);
    roll.advantage.copy_to_host(adv.data(),rows);roll.maneuver_decisions.copy_to_host(info.data(),rows);
    nn::CpuMlp<float> updated(chooser::actor_spec());updated.params()=actor.get_params();
    std::ofstream out(output/("request-decisions-"+std::to_string(update)+".csv"));
    out.exceptions(std::ios::badbit|std::ios::failbit);
    out<<"lane,slot,depth_mm,turn_before,action,gap_mm,forecast_room,advantage,p_straight_before,p_straight_after,p_reverse_before,p_reverse_after\n";
    out<<std::setprecision(9);
    for(int t=0;t<decisions;++t){
        updated.forward(obs.data()+t*worlds*channels,worlds);
        for(int lane=0;lane<worlds;++lane){
            const int i=t*worlds+lane;const auto* state=obs.data()+i*channels;
            const int previous=(state[27]>0)-(state[27]<0);
            float pre[actions],post[actions];rl::log_softmax(before.data()+i*actions,actions,pre);
            rl::log_softmax(updated.output()+lane*actions,actions,post);
            if(choices[i]<0 || choices[i]>=actions || std::abs(pre[choices[i]]-old_lp[i])>1.e-4f)
                throw std::runtime_error("Request sampling and PPO log probabilities disagree");
            double p0=0,q0=0,pr=0,qr=0;
            for(int a=0;a<actions;++a){
                const auto rate=chooser::action_rate_deg_s(a);
                if(rate==0){p0+=std::exp(pre[a]);q0+=std::exp(post[a]);}
                if(rate*previous<0){pr+=std::exp(pre[a]);qr+=std::exp(post[a]);}
            }
            const bool room=info[i].valid && *std::max_element(state+35,state+65)>0.f;
            out<<lane<<','<<t<<','<<std::lround(-1000*tail::distant_map::depth_at(info[i].depth))<<','
               <<previous<<','<<choices[i]<<','<<50.f*state[tail::bank::CertifiedGap]<<','<<room<<','
               <<adv[i]<<','<<p0<<','<<q0<<','<<pr<<','<<qr<<'\n';
        }
    }
}

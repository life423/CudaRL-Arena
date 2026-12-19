import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {readFileSync,writeFileSync} from 'node:fs';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {csv} from '../pond-flexible-tail-qualification/publication.mjs';
const root=fileURLToPath(new URL('../../',import.meta.url));
const evidence=path.join(root,'assets/research-evidence/pond-flexible-tail-shore-root-cause-v1');
const groups=[];
const comparisons=[];
const sum=(items,fn)=>items.reduce((n,x)=>n+fn(x),0);
const count=(items,fn)=>items.filter(fn).length;
for(const scope of ['fixed','unseen','stalls']){
    const dir=scope==='fixed'?'forks':scope;
    const branchFile=scope==='fixed'?'fixed-forks-cpu.csv':'forks-cpu.csv';
    const branches=csv(path.join(evidence,dir,branchFile));
    const deviceBranches=csv(path.join(evidence,dir,scope==='fixed'?'fixed-forks.csv':'forks.csv'));
    const scores=csv(path.join(evidence,'policy',scope+'-action-scores.csv'));
    const rewards=csv(path.join(evidence,'policy',scope+'-rewards.csv'));
    const motion=csv(path.join(evidence,'policy',scope+'-motion.csv'));
    assert.equal(branches.length,4*scores.length);
    assert.equal(deviceBranches.length,branches.length);
    assert.equal(rewards.length,scores.length);
    const mismatches={pass:0,guard:0,safe_with_15mm_end:0};
    for(const [i,r] of branches.entries()){
        const g=deviceBranches[i];
        for(const k of ['id','action','hold_decisions','plan'])assert.equal(g[k],r[k]);
        for(const k of Object.keys(mismatches))if(g[k]!==r[k])mismatches[k]++;
    }
    comparisons.push({scope,branches:branches.length,cpu_gpu_mismatches:mismatches});
    const byState=new Map();
    for(const row of branches){
        if(!byState.has(row.id))byState.set(row.id,[]);
        byState.get(row.id).push(row);
    }
    const key=r=>r.id+'/'+r.action;
    const policy=new Map(scores.map(r=>[key(r),r]));
    const reward=new Map(rewards.map(r=>[key(r),r]));
    assert.equal(motion.length,16*byState.size);
    const telemetry=new Map(motion.map(r=>[key(r),r]));
    for(const [id,rows] of byState) {
        const {owner,control,phase,depth_mm,chosen}=rows[0];
        const hold=rows.filter(r=>r.plan==='held');
        const single=rows.filter(r=>r.hold_decisions==='1');
        assert.equal(hold.length,15);assert.equal(single.length,15);
        assert.equal(new Set(hold.map(r=>r.action)).size,15);
        assert.equal(telemetry.get(id+'/-1').stage,'before');
        for(const r of hold){
            const score=policy.get(key(r));
            assert.equal(telemetry.get(key(r)).stage,'after_pulse');
            assert.equal(score[owner+'_choice'],chosen);
            assert.equal(reward.get(key(r)).action,r.action);
        }
        const selected=hold.find(r=>r.action===chosen);
        const self=policy.get(key(selected)),base=reward.get(key(selected));
        const options=hold.map(r=>policy.get(key(r)));
        const top=options.find(r=>r.action===self.candidate_choice);
        const runner=options.filter(r=>r!==top).sort((a,b)=>+b.candidate_logit-(+a.candidate_logit))[0];
        const runnerDelta=(+top.candidate_logit-(+runner.candidate_logit))-(+top.masked_logit-(+runner.masked_logit));
        const p=owner==='parent'?'parent_probability':'candidate_probability';
        const valid=r=>policy.get(key(r)).prediction_valid==='1';
        const positive=r=>Number(policy.get(key(r)).pred_min_gap_mm)>0;
        const recovered=single.filter(r=>r.pass==='1');
        const best=recovered.slice().sort((a,b)=>+policy.get(key(b))[p]-Number(policy.get(key(a))[p]))[0];
        const same=single.find(r=>r.action===chosen);
        groups.push({scope,id,owner,depth_mm,phase,control,chosen,masked_choice:self.masked_choice,
            candidate_choice:self.candidate_choice,parent_choice:self.parent_choice,
            full_winner_over_runner_logit_margin:+top.candidate_logit-(+runner.candidate_logit),
            forecast_contribution_to_that_margin:runnerDelta,
            forecast_probability_total_variation:.5*sum(options,r=>Math.abs(+r.candidate_probability-(+r.masked_probability))),
            source_probability:+self[p],candidate_probability:+self.candidate_probability,
            masked_probability_of_source:+self.masked_probability,
            held24_guard: +selected.guard,held24_valid:+valid(selected),
            chosen_pred_gap_mm:+self.pred_min_gap_mm,held24_actual_min_mm:+selected.actual_min_gap_mm,
            actual_clear_held:count(hold,r=>r.guard==='0'),valid_actual_clear_held:count(hold,r=>valid(r)&&r.guard==='0'),
            pred_clear_held:count(hold,r=>valid(r)&&positive(r)),
            false_safe_held:count(hold,r=>valid(r)&&positive(r)&&r.guard!=='0'),
            false_hazard_held:count(hold,r=>valid(r)&&!positive(r)&&r.guard==='0'),
            valid_forecasts:count(hold,valid),
            forecasts_at_input_limit:count(hold,r=>valid(r)&&Math.abs(Number(policy.get(key(r)).pred_min_gap_mm))>=80),
            source_40s_pass:+same.pass,witness_actions_1_pulse:recovered.length,
            source_probability_mass_of_recovering_pulses:sum(recovered,r=>+policy.get(key(r))[p]),
            most_probable_recovering_pulse:best?.action??'',probability_of_best_pulse:best?+policy.get(key(best))[p]:'',
            source_immediate_reward:+base.immediate_total,source_immediate_room_cost:+base.immediate_room_cost,
            safe_pulses_with_better_immediate_reward:count(recovered,r=>+reward.get(key(r)).immediate_total>+base.immediate_total+1e-6),
            highest_pulse_40s_discounted_return:base.decisions_budget==='50'?Math.max(...single.map(r=>+reward.get(key(r)).discounted_return)):'',
            source_40s_discounted_return:base.decisions_budget==='50'?+base.discounted_return:''});
    }
}
const fields=Object.keys(groups[0]);
writeFileSync(path.join(evidence,'policy/decisions.csv'),[fields.join(','),...groups.map(r=>fields.map(k=>r[k]).join(','))].join('\n')+'\n');
const result=[];
for(const scope of ['fixed','unseen','stalls'])for(const owner of ['parent','candidate']){
    const states=groups.filter(r=>r.scope===scope&&r.owner===owner);
    if(states.length===0)continue;
    const clear=sum(states,r=>r.actual_clear_held),forecasts=sum(states,r=>r.valid_forecasts);
    result.push({scope,owner,decision_states:states.length,candidate_action_flips_when_masked:count(states,r=>r.candidate_choice!==r.masked_choice),
        mean_full_winner_over_runner_logit_margin:sum(states,r=>r.full_winner_over_runner_logit_margin)/states.length,
        mean_abs_forecast_contribution_to_margin:sum(states,r=>Math.abs(r.forecast_contribution_to_that_margin))/states.length,
        mean_forecast_probability_total_variation:sum(states,r=>r.forecast_probability_total_variation)/states.length,
        source_choice_forecast_clear_but_hits_guard:count(states,r=>r.held24_valid&&r.chosen_pred_gap_mm>0&&r.held24_guard!==0),
        all_held_forecasts:forecasts,unavailable_held_forecasts:15*states.length-forecasts,
        forecasts_at_input_limit:sum(states,r=>r.forecasts_at_input_limit),native_clear:clear,
        native_clear_with_valid_forecast:sum(states,r=>r.valid_actual_clear_held),
        false_safe:sum(states,r=>r.false_safe_held),false_hazard:sum(states,r=>r.false_hazard_held),
        sources_failing_40s_but_a_single_pulse_recovers:count(states,r=>!r.source_40s_pass&&r.witness_actions_1_pulse>0),
        better_immediate_reward_on_some_recovering_action:count(states,r=>!r.source_40s_pass&&r.safe_pulses_with_better_immediate_reward>0)});
}
writeFileSync(path.join(evidence,'policy/summary.json'),JSON.stringify(result,null,2)+'\n');
const reference=JSON.parse(readFileSync(path.join(root,'assets/research-evidence/pond-flexible-tail-maneuver-room-v1/protected-inputs.json'),'utf8'));
const hash=f=>createHash('sha256').update(readFileSync(path.join(root,f))).digest('hex').toUpperCase();
for(const file of reference)assert.equal(hash(file.path),file.sha256);
const candidateHash=hash('assets/research-evidence/pond-flexible-tail-maneuver-room-v1/training/actor-8.bin');
assert.equal(candidateHash,'8A2B6D895A2AEFFE403F45DD7C1163B9A4D3B268AF0040BFAC672625A8D9CC05');
writeFileSync(path.join(evidence,'policy/verification.json'),JSON.stringify({
    states:groups.length,actions_per_state:15,trajectories_per_action:4,branches:sum(comparisons,r=>r.branches),
    cpu_gpu_comparisons:comparisons,protected_files_matched:reference.length,candidate_sha256:candidateHash,optimizer_updates:0
},null,2)+'\n');
console.log(JSON.stringify(result));

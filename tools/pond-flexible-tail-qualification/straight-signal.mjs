// Offline, one complete on-policy rollout. Usage: node straight-signal.mjs SIGNAL.csv
import assert from 'node:assert/strict';
import {csv} from './publication.mjs';

assert.equal(process.argv.length,3,'Expected one native rollout CSV');
const rows=csv(process.argv[2]), worlds=1024, steps=24, temperature=.5;
const groups=['interior','tangent','moving'], depths=[72,75,80];
const slots=new Set(),lanes=new Map();
const novelty=['near_right','near_ahead','near_left','far_right','far_ahead','far_left','current_novelty'];
const integers={lane:worlds-1,t:steps-1,action:14,greedy:14,done:1,truncated:1,region_hits:4};
assert.equal(rows.length,worlds*steps,'Incomplete rollout');
for(const r of rows){
    for(const k of [...Object.keys(integers),...novelty,'depth','p_straight','reward','adv','adv_norm']){
        assert(r[k]?.trim() && Number.isFinite(+r[k]),'Missing or invalid '+k);
        r[k]=+r[k];
    }
    for(const [k,max] of Object.entries(integers))
        assert(Number.isInteger(r[k]) && r[k]>=0 && r[k]<=max,'Invalid '+k);
    for(const k of [...novelty,'p_straight'])assert(r[k]>=0 && r[k]<=1,'Out of range '+k);
    assert(groups.includes(r.group) && depths.includes(r.depth) && r.truncated<=r.done);
    const slot=r.t*worlds+r.lane, cohort=r.group+'/'+r.depth;
    assert(!slots.has(slot),'Repeated lane and decision');
    assert.equal(lanes.get(r.lane)??cohort,cohort,'Lane changed practice group or depth');
    slots.add(slot); lanes.set(r.lane,cohort);
    r.straight=r.action%5===2;
    r.score=(Number(r.straight)-r.p_straight)*r.adv_norm/temperature;
    r.near=r.near_ahead>Math.max(r.near_left,r.near_right);
    r.far=r.far_ahead>Math.max(r.far_left,r.far_right);
}
const mean=(a,fn)=>a.length?a.reduce((s,r)=>s+fn(r),0)/a.length:null;
function outcomes(a){
    return {n:a.length,mean_reward:mean(a,r=>r.reward),mean_adv:mean(a,r=>r.adv),
        mean_adv_norm:mean(a,r=>r.adv_norm),mean_region_hits:mean(a,r=>r.region_hits),
        true_terminals:a.filter(r=>r.done&&!r.truncated).length,truncations:a.filter(r=>r.truncated).length};
}
function summarize(a){
    const straight=outcomes(a.filter(r=>r.straight)),turn=outcomes(a.filter(r=>!r.straight));
    const greedy=a.filter(r=>r.greedy%5===2).length;
    const score=mean(a,r=>r.score), residual=new Map();
    // CR1 variance of the decision-weighted mean, allowing unequal context counts by lane.
    for(const r of a)residual.set(r.lane,(residual.get(r.lane)??0)+r.score-score);
    const g=residual.size,ss=[...residual.values()].reduce((s,x)=>s+x*x,0);
    return {n:a.length,lanes:g,straight,turn,greedy_straight:greedy,
        sampled_fraction:a.length?straight.n/a.length:null,greedy_fraction:a.length?greedy/a.length:null,
        mean_p_straight:mean(a,r=>r.p_straight),straight_score:score,
        lane_cluster_se:g>1?Math.sqrt(g/(g-1)*ss)/a.length:null};
}
function contexts(a){
    return {all:summarize(a),ahead_80mm:summarize(a.filter(r=>r.near)),
        ahead_240mm:summarize(a.filter(r=>r.far)),ahead_both:summarize(a.filter(r=>r.near&&r.far)),
        ahead_either:summarize(a.filter(r=>r.near||r.far))};
}
console.log(JSON.stringify({
    temperature,
    interpretation:[
        'Straight means any speed with zero turn rate. Greedy uses the highest-scoring joint action.',
        'Ahead means strictly higher novelty than both side probes at that range. Contexts overlap.',
        'Group averages compare different sampled states and do not establish causal effects.',
        'Score is the mean (straight indicator minus straight probability) times logged normalized advantage divided by temperature. Positive favors increasing the shared straight logit at collection weights. This excludes entropy, later PPO passes and Adam.',
        'Standard errors cluster all decisions within each lane and assume independent lanes. Null indicates insufficient observations.'
    ],
    overall:contexts(rows),
    by_group:Object.fromEntries(groups.map(k=>[k,contexts(rows.filter(r=>r.group===k))])),
    decisions_by_depth_mm:Object.fromEntries(depths.map(d=>[d,rows.filter(r=>r.depth===d).length]))
},null,2));

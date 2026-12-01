import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import {repo,hash} from './shore-boundary-run.mjs';
import {csv} from './publication.mjs';
const root=path.join(repo,'assets/research-evidence/pond-flexible-tail-request-diagnostic-v1');
const original=path.join(root,'../pond-flexible-tail-request-selection-v1/data/training/request-decisions-1.csv');
const load=file=>csv(file).map(r=>Object.fromEntries(Object.entries(r).map(([k,v])=>[k,Number(v)])));
const old=load(original),rows=load(path.join(root,'replay/reconstructed.csv'));
assert.equal(rows.length,24576);assert.equal(rows.length,old.length);
const sum=a=>a.reduce((x,y)=>x+y,0),mean=a=>sum(a)/a.length,max=a=>Math.max(...a);
const errors={logp:0,advantage:0,gap:0,straight:0,reverse:0};let terminal=0,truncated=0;
for(const [i,r] of rows.entries()){
    const o=old[i];assert.equal(r.action,o.action);assert.equal(r.slot,o.slot);assert.equal(r.lane,o.lane);
    for(const [k,delta] of Object.entries({logp:r.logp_error,advantage:r.raw-o.advantage,gap:r.gap_mm-o.gap_mm,
        straight:r.p_straight-o.p_straight_before,reverse:r.p_reverse-o.p_reverse_before}))errors[k]=Math.max(errors[k],Math.abs(delta));
    terminal+=r.done&&!r.trunc?1:0;truncated+=r.trunc;
}
assert(errors.logp<1e-4&&errors.advantage<1e-5&&errors.gap<1e-5&&errors.straight<1e-5&&errors.reverse<1e-5);
const examples=[],trials=[],components=['transport','visit','stall','stop','regional','tangent'];
let maxFirstRewardError=0,maxFirstValueError=0,maxFirstPError=0;
for(const line of fs.readFileSync(path.join(root,'states.txt'),'utf8').trim().split(/\r?\n/)){
    const [slot,lane,a]=line.split(' ').map(Number),i=slot*1024+lane,r=rows[i],o=old[i];
    const data=load(path.join(root,'forks',lane+'.csv'));
    for(const rep of [0,1,2,3])for(const kind of [0,1,2]){
        const s=data.filter(x=>x.rep===rep&&x.kind===kind),first=s[0],last=s.at(-1);assert.equal(first.slot,slot);
        assert(s.length===24||last.fault);
        if(first.factual && !rep){
            assert.equal(first.action,a);
            maxFirstRewardError=Math.max(maxFirstRewardError,Math.abs(first.reward-r.reward));
            maxFirstValueError=Math.max(maxFirstValueError,Math.abs(first.V-r.value));
            maxFirstPError=Math.max(maxFirstPError,Math.abs(first.p-r.p_old));
            examples.push({slot,lane,depth:o.depth_mm,prior_sign:o.turn_before,gap:o.gap_mm,kind,action:a,
                V:r.value,raw:r.raw,norm:r.norm,p_before:r.p_old,p_after:r.p_new,immediate:r.reward});
        }
        const piece=Object.fromEntries(components.map(k=>[k,sum(s.map((x,j)=>x[k]*.994**j))]));
        assert(Math.abs(sum(Object.values(piece))-last.discounted)<2e-5);
        // A full physical window can outlast a training episode. Also report the
        // learner's discounted return up to that clock with pre-reset bootstrap.
        const cutoff=s.findIndex(x=>x.fault||x.training_clock_expired);
        const end=cutoff<0?s.length-1:cutoff,clipped=s[end];
        const bootstrap=clipped.fault?0:.994**(end+1)*clipped.Vnext;
        const advantages=s.slice(0,end+1).map(x=>x.reward+.994*x.Vnext-x.V);
        trials.push({lane,slot,rep,kind,incoming_sign:o.turn_before,tangent_lesson:[2,3].includes(Math.floor(lane/2)%8)?1:0,
            training_clock_expired:last.training_clock_expired,first_p:first.p,updated_p:first.p_after_first,first_forward:first.forward_mm,first_speed:first.path_mm/first.seconds,
            first_gap:first.min_gap_mm,first_rate:first.turn_deg/first.seconds*o.turn_before,first_reward:first.reward,
            forward:last.forward_mm,speed:last.path_mm/last.seconds,gap:last.min_gap_mm,rate:last.turn_deg/last.seconds*o.turn_before,
            stall_s:last.max_stall_s,near:last.max_near_s,fault:last.fault,sustained:!last.fault&&last.max_near_s>=14.999999?1:0,
            ret:last.discounted,boot_return:clipped.discounted+bootstrap,
            gae:sum(advantages.map((x,j)=>x*(.994*.98)**j)),...piece});
    }
}
assert.equal(examples.length,18);assert.equal(trials.length,216);
assert(maxFirstRewardError<.0005&&maxFirstValueError<.001&&maxFirstPError<.0001);
// Only the four derived summaries are replaceable. Raw receipts, snapshots,
// training data and native traces stay immutable.
function derived(file,contents){
    const dest=path.join(root,file);
    fs.writeFileSync(dest+'.tmp',contents,{flag:'wx'});fs.renameSync(dest+'.tmp',dest);
}
const csvOut=(file,rs)=>derived(file,Object.keys(rs[0]).join(',')+'\n'+rs.map(r=>Object.values(r).join(',')).join('\n')+'\n');
csvOut('samples.csv',examples);csvOut('paired-outcomes.csv',trials);
const avg=(rs,k)=>mean(rs.map(r=>r[k]));
const group=(rs,ks)=>Object.fromEntries(ks.map(k=>[k,avg(rs,k)]));
const states=examples.map(e=>{
    const q=[0,1,2].map(kind=>group(trials.filter(t=>t.lane===e.lane&&t.kind===kind),['ret','boot_return','gae','near','fault']));
    return {lane:e.lane,depth:e.depth,direction:e.prior_sign,
        delta_straight:q[1].ret-q[0].ret,delta_reverse:q[2].ret-q[0].ret,
        delta_straight_gae:q[1].gae-q[0].gae,delta_reverse_gae:q[2].gae-q[0].gae,
        delta_straight_boot:q[1].boot_return-q[0].boot_return,delta_reverse_boot:q[2].boot_return-q[0].boot_return,
        delta_straight_near:q[1].near-q[0].near,delta_reverse_near:q[2].near-q[0].near};
});
csvOut('state-differences.csv',states);
const groups=[0,1,2].map(kind=>{
    const rs=trials.filter(r=>r.kind===kind),samples=examples.filter(r=>r.kind===kind);
    return {kind,n:rs.length,...group(rs,['first_forward','first_speed','first_gap','first_rate','first_reward','forward','speed','gap','rate','stall_s','near','ret','boot_return','gae',...components]),
        max_stall:Math.max(...rs.map(r=>r.stall_s)),clearance_stops:rs.filter(r=>r.fault===2).length,sustained:sum(rs.map(r=>r.sustained)),
        sampled:group(samples,['V','raw','norm','p_before','p_after'])};
});
for(const receipt of ['replay','forks'])for(const b of JSON.parse(fs.readFileSync(path.join(root,receipt+'.receipt.json'))).bound)assert.equal(hash(path.resolve(repo,b.file)),b.sha256);
const diffs=fs.readFileSync(path.join(root,'development/interventions.json'),'utf8');
// At the behavior policy the ratio is one. Compute the policy-surrogate
// derivative for adding the same bias to the three straight logits. This is
// a diagnostic derivative, excluding entropy, clipping later in the update,
// Adam moments and hidden-weight gradients. No parameters are modified.
const signal={};
for(const [i,r] of rows.entries()){
    const o=old[i],room=o.turn_before!==0&&o.gap_mm>0&&o.gap_mm<=20&&o.forecast_room===1;
    const group=Math.floor(r.lane/2)%8,cohort=group<2?'moving':group<4?'tangent':'interior';
    for(const key of ['all',cohort,room?'near_turn_with_room':'remaining']){
        const g=signal[key]??={rows:0,straight_draws:0,positive_straight:0,positive_draw_but_probability_fell:0,
            derivative_sum:0,straight_mean_normalized_A:0,mean_delta_straight_mass:0};
        const straight=r.action%5===2;
        ++g.rows;g.derivative_sum+=r.norm*(Number(straight)-r.p_straight);
        g.mean_delta_straight_mass+=o.p_straight_after-o.p_straight_before;
        if(straight){
            ++g.straight_draws;g.straight_mean_normalized_A+=r.norm;g.positive_straight+=r.norm>0;
            g.positive_draw_but_probability_fell+=r.norm>0&&r.p_new<r.p_old;
        }
    }
}
for(const g of Object.values(signal)){
    g.derivative_mean=g.derivative_sum/g.rows;g.straight_mean_normalized_A/=g.straight_draws;g.mean_delta_straight_mass/=g.rows;
}
const summary={verified_rows:rows.length,errors,terminal,truncated,maxFirstRewardError,maxFirstValueError,maxFirstPError,groups,
    expired:trials.filter(t=>t.training_clock_expired).length,by_state:states,signal,development:JSON.parse(diffs)};
derived('results.json',JSON.stringify(summary,null,2)+'\n');
console.log(JSON.stringify({errors,groups,expired:summary.expired}));

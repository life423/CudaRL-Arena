// Postprocess the native counterfactuals. No chooser, simulator or optimizer calls.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import {join} from 'node:path';
import {hash,repo} from './shore-boundary-run.mjs';
import {csv,stallPass} from './publication.mjs';

const root=join(repo,'assets/research-evidence/pond-flexible-tail-overlap-escape-v1',process.argv[2]??'replay');
const read=f=>JSON.parse(fs.readFileSync(f,'utf8').replace(/^\uFEFF/,''));
const receipt=read(join(root,'receipt.json'));
for(const p of receipt.inputs)assert.equal(hash(join(repo,p.file)),p.sha256);
const source=join(root,'traces/endurance_godot_rest.csv');
assert.equal(hash(source),receipt.trace);
assert.equal(receipt.trace,hash(join(repo,'assets/research-evidence/pond-flexible-tail-overlap-v1/continuous/traces/endurance_godot_rest.csv')));
assert.equal(receipt.optimizer_steps,0);
const base=csv(source),end=base.at(-1);
const decisions=base.filter(x=>x.event==='decision');
assert.equal(+end.fault,2);
const tail=decisions.slice(decisions.findLastIndex(x=>+x.action!==10)+1).reverse();
const file=join(root,'branches.csv');
assert.equal(hash(file),receipt.branches);
const rows=csv(file),passed=r=>r.pass==='1';
const trace=r=>csv(join(root,'paths',r.trace));
const count=(a,f)=>a.filter(f).length;
const near=(a,b,eps=.0001)=>assert(Math.abs(Number(a)-Number(b))<eps,`${a} vs ${b}`);
assert.equal(rows.length,receipt.decisions*15);
const tested=tail.slice(0,receipt.decisions);
const paths={};
for(const [i,r] of rows.entries()){
    const a=i%15,t=Math.floor(i/15),cue=tested[t];
    assert.equal(+r.control,+cue.control);
    assert.equal(+r.action,a);
    assert.equal(+r.original,+cue.action);
    assert.equal(+r.request_mm_s,[6,8,12][Math.floor(a/5)]);
    assert.equal(+r.rate_deg_s,(a%5-2)*4);
    near(r.gap_mm,cue.clearance_bound_mm);near(r.actual_mm_s,cue.actual_COM_speed_mm_s);
    near(+r.cue_s+Number(r.lead_s),end.time_s);
    near(+r.accepted,+r.end_s*800);
    const finished=+r.fault===0&&+r.accepted===1440000&&+r.attempted===1440000;
    assert.equal(passed(r),finished&&r.motion_pass==='1'&&stallPass(r)&&+r.min_after_mm>0);
    const seq=trace(r);
    assert.equal(seq.length,+r.autonomous_decisions+2);
    for(const [j,p] of seq.slice(0,-1).entries()){
        assert.equal(+p.control,+r.control+j*40);
        assert.equal(+p.issued,j===0?a:+p.greedy);
        assert.equal(+p.fault,0);
        if(!j){assert.equal(p.greedy,r.original);near(p.x_m,cue.x_m);near(p.z_m,cue.z_m);}
        if(a===10){
            const orig=j<=t?tested[t-j]:null;
            assert(orig);near(orig.x_m,p.x_m);near(orig.z_m,p.z_m);
            assert.equal(p.issued,orig.action);
        }
    }
    near(seq.at(-1).time_s,r.end_s);
    assert.equal(seq.at(-1).fault,r.fault);
    assert.equal(seq.at(-1).cells,r.cells);
    if(a===10){near(r.end_s,end.time_s);assert.equal(r.fault,end.fault);}
    paths[r.trace]=hash(join(root,'paths',r.trace));
}
const best=rows.find(passed);
const latest=rows.filter(x=>x.control===best.control);
const later=rows.filter(x=>+x.control>+best.control);
assert(later.every(x=>+x.fault===2));
const alternatives=rows.filter(x=>x.action!==x.original);
const summarize=xs=>({n:xs.length,safe:count(xs,passed),nativeFinishes:count(xs,r=>r.fault==='0'),
    lastSafe:xs.find(passed)?.cue_s??null});
const stats={tested:tested.length,first:tested.at(-1).time_s,last:tested[0].time_s,original_stop_s:end.time_s,
    control:summarize(rows.filter(x=>x.action===x.original)),alternatives:summarize(alternatives),
    straightAt12:summarize(rows.filter(r=>+r.action===12)),slowerSameTurn:summarize(rows.filter(r=>[0,5].includes(+r.action))),
    allStraight:summarize(rows.filter(r=>+r.rate_deg_s===0)),opposite:summarize(rows.filter(r=>+r.rate_deg_s>0)),
    byAction:Array.from({length:15},(_,a)=>({action:a,...summarize(rows.filter(r=>+r.action===a))})),
    latestTime:best.cue_s,qualified:latest.filter(passed),laterBranches:later.length,
    laterAlternatives:count(later,x=>x.action!==x.original),longestLater:later.reduce((a,b)=>+a.end_s>+b.end_s?a:b)};
const save=(name,data)=>fs.writeFileSync(join(root,name),JSON.stringify(data,null,2)+'\n',{flag:'wx'});
save('summary.json',stats);save('path-hashes.json',paths);
console.log(stats.tested,stats.alternatives,stats.latestTime,stats.laterBranches,stats.allStraight,stats.slowerSameTurn);

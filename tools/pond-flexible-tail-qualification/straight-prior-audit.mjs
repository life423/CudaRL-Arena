// Frozen split-2 trace audit. Optional argument is a split actor with only row 5 changed.
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import path from 'node:path';
import {repo,hash} from './shore-boundary-run.mjs';
import {csv} from './publication.mjs';

const root=path.join(repo,'assets/research-evidence');
const study=path.join(root,'pond-flexible-tail-split-chooser-v1/split');
const map=path.join(root,'pond-flexible-tail-pond-map-v1');
const json=file=>JSON.parse(readFileSync(file,'utf8'));
const files=json(path.join(study,'result.json')).files;
function archived(name){
    const file=path.join(study,'training',name);
    assert.equal(hash(file),files.find(x=>x.file===name).sha256);
    return readFileSync(file);
}
const actor=archived('actor-2.bin'),optimizer=archived('optimizer-2.bin');
const sha=json(path.join(map,'split.receipt.json')).inputs[3].sha256;
assert.equal(sha,hash(path.join(study,'training/actor-2.bin')));
assert.equal(actor.readUInt32LE(24),0x31504853);
assert.equal(actor.readUInt32LE(28),1);
assert.equal(actor.readUInt32LE(32),1);
assert.equal(actor.readBigUInt64LE(60),2607n);
assert.equal(actor.readBigUInt64LE(68+2607*4),264n);
assert.equal(optimizer.readBigUInt64LE(32),actor.readBigUInt64LE(16));
assert.equal(optimizer.readBigUInt64LE(60),2145n);
const at=68+2145*4;
const lr=optimizer.readFloatLE(at),b1=optimizer.readFloatLE(at+4),b2=optimizer.readFloatLE(at+8);
const age=optimizer.readUInt32LE(at+20),invT=optimizer.readFloatLE(56);
assert.equal(age,2);assert.equal(invT,2);assert.equal(optimizer.readBigUInt64LE(at+24),264n);
const sum=a=>a.reduce((x,y)=>x+y,0);
const mean=a=>sum(a)/a.length;
const rates=[-8,-4,0,4,8];
const features=32,straight=5,headStart=76+2607*4;
function head(buf,row){
    assert.equal(buf.length,headStart+264*4);
    const w=i=>buf.readFloatLE(headStart+4*i);
    const out=Array.from({length:features},(_,i)=>w(row*features+i));
    out.push(w(8*features+row));
    assert(out.every(Number.isFinite));
    return out;
}
// On a tanh vector each feature is in [-1,1]. This bounds the difference of
// two linear scores without reconstructing unrecorded hidden activations.
function bounds(u,v){
    const d=u.map((x,i)=>x-v[i]),bias=d.pop(),span=sum(d.map(Math.abs));
    return [bias-span,bias+span];
}
const base=head(actor,straight);
const intervals=rates.map((_,i)=>bounds(head(actor,3+i),base));
const roundoff=2e-6;
// Cauchy-Schwarz on the bias-corrected first and second moment weights.
// Dropping positive epsilon gives an upper bound in real arithmetic.
function maxMovement(steps){
    let movement=0;
    for(let t=age+1;t<=age+steps;t++){
        let q=0;
        for(let i=0;i<t;i++){
            const a=(1-b1)*b1**i/(1-b1**t),b=(1-b2)*b2**i/(1-b2**t);
            q+=a*a/b;
        }
        movement+=2*(features+1)*lr*Math.sqrt(q);
    }
    return movement;
}
const habitat=json(path.join(repo,'flexible-tail-preview/habitat.json'));
const traces={},byStart={},all=[];
function summarize(rows){
    const gaps=rows.map(x=>x.gap).sort((a,b)=>a-b),n=gaps.length;
    return {decisions:n,rank_counts_1_to_5:rates.map((_,i)=>rows.filter(x=>x.rank===i+1).length),
        min_gap:gaps[0],median_gap:(gaps[(n-1)>>1]+gaps[n>>1])/2,max_gap:gaps[n-1],
        mean_straight_probability:mean(rows.map(x=>x.p)),
        inherited_turn_certain:rows.filter(x=>x.gap>intervals[x.turn][1]+roundoff).length};
}
for(const name of ['godot_rest','northeast','west','southwest']){
    const file=path.join(map,'split/traces','endurance_'+name+'.csv');
    traces[name]=hash(file);
    const decisions=csv(file).filter(r=>r.event==='decision');
    assert.equal(decisions.length,2249);
    const rows=decisions.map((r,i)=>{
        assert.equal(+r.control,40*(i+1));
        const z=Array.from({length:15},(_,j)=>Number(r['logit'+j]||NaN));
        assert(z.every(Number.isFinite));
        const m=Math.max(...z),turn=+r.action%5;
        assert.equal(z.indexOf(m),+r.action);
        const best=rates.map((_,j)=>Math.max(z[j],z[5+j],z[10+j]));
        const weights=z.map(x=>Math.exp((x-m)*invT));
        const slope=Math.hypot(r.x_m/habitat.flat_radius_x_m,r.z_m/habitat.flat_radius_z_m)>1;
        return {gap:m-best[2],turn,rank:1+best.filter(x=>x>best[2]).length,slope,
            p:(weights[2]+weights[7]+weights[12])/sum(weights)};
    });
    byStart[name]=summarize(rows);
    all.push(...rows);
}
const report={actor_sha256:sha,trace_sha256:traces,scope:'Fixed greedy trace states. Probabilities use the training temperature and sum all three speeds.',
    temperature:1/invT,turn_deg_s:rates,turn_minus_straight_correction_bounds:intervals,
    gap_units:'Raw highest score minus highest straight score, before temperature scaling.',
    continuation:{age,lr,beta1:b1,beta2:b2,max_gap_change_four_steps:maxMovement(4),
        assumptions:'Same Adam settings and age, frozen priors and tanh features, both output rows free to change. Real arithmetic.'},
    all:summarize(all),over_slope:summarize(all.filter(x=>x.slope)),by_start:byStart};
if(process.argv[2]){
    const candidate=readFileSync(process.argv[2]);
    assert.deepEqual(candidate.subarray(24,headStart),actor.subarray(24,headStart),'Changed schema, prior or bindings');
    for(let row=0;row<8;row++)if(row!==straight)assert.deepEqual(head(candidate,row),head(actor,row),'Changed another row');
    const [lo,hi]=bounds(head(candidate,straight),base);
    const wins=d=>all.filter(x=>x.gap<d).length;
    const prob=d=>mean(all.map(x=>1/(1+(1/x.p-1)*Math.exp(-d*invT))));
    report.comparison={actor_sha256:hash(process.argv[2]),straight_score_delta_bounds:[lo,hi],
        greedy_straight_count_bounds:[wins(lo-roundoff),wins(hi+roundoff)],
        mean_straight_probability_bounds:[prob(lo-roundoff),prob(hi+roundoff)],
        scope:'Hidden activations are absent from the trace. Intervals bound changes on the same inputs, without simulating any swim.'};
}
console.log(JSON.stringify(report,null,2));

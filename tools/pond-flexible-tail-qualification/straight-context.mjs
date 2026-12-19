// Read-only comparison of the PPO batches and the four paired split-2 swims.
import {readFileSync} from 'node:fs';
import path from 'node:path';
import assert from 'node:assert/strict';
import {repo,hash} from './shore-boundary-run.mjs';
import {csv,continuousPass} from './publication.mjs';
import {historicalInputHash} from './long-memory-review.mjs';
const evidence=path.join(repo,'assets/research-evidence');
const archived=path.join(evidence,'pond-flexible-tail-pond-map-v1/split');
const study=path.join(evidence,'pond-flexible-tail-straight-credit-v1');
const data=path.join(study,'data'),training=path.join(data,'training');
const json=f=>JSON.parse(readFileSync(f,'utf8'));
const result=json(path.join(data,'result.json'));
const comparison=json(path.join(study,'comparison.json'));
assert.equal(comparison.step,result.selected);
for(const {file,sha256} of result.hashes)assert.equal(hash(path.join(training,file)),sha256);
for(const {file,sha256} of json(path.join(data,'bindings.json')).pins){
    const current=historicalInputHash(file,sha256);
    // When tools evolve, check the exact pre-run source snapshot. Never
    // substitute the snapshot for weights, measured evidence or executables.
    if(current!==sha256 && file.startsWith('tools'+path.sep)){
        const captured=path.join(repo,'build/flexible-tail/straight-credit-v1/source',path.basename(file));
        assert.equal(hash(captured),sha256,file);
    }else assert.equal(current,sha256,file);
}
assert.equal(result.batches.length,4);
const sum=(a,f)=>a.reduce((s,r)=>s+f(r),0);
const avg=(a,f)=>a.length?sum(a,f)/a.length:null;
const count=(a,f)=>a.filter(f).length;
function probes(a){
    const directions=['near','far'].map(p=>a.map(r=>{
        const x=['right','ahead','left'].map(k=>Number(r[p+'_'+k]));
        assert(x.every(v=>Number.isFinite(v)&&v>=0&&v<=1));
        return {tied:Math.max(...x)===Math.min(...x),ahead:x[1]>Math.max(x[0],x[2])};
    }));
    const [near,far]=directions;
    return {n:a.length,tie80:count(near,x=>x.tied),tie240:count(far,x=>x.tied),
        ahead80:count(near,x=>x.ahead),ahead240:count(far,x=>x.ahead),
        ahead_either:count(near,(x,i)=>x.ahead||far[i].ahead)};
}
const rows=result.batches.flatMap((batch,i)=>{
    const r=csv(path.join(training,'batch-'+(i+1),'signal.csv'));
    assert.equal(r.length,24576);
    assert.equal(batch.first_draw,String(48+24*i));
    assert.equal(probes(r).ahead_either,json(path.join(data,'signal-'+(i+1)+'.json')).overall.ahead_either.n);
    return r;
});
const ahead=r=>['near','far'].some(p=>+r[p+'_ahead']>Math.max(+r[p+'_right'],+r[p+'_left']));
const straight=r=>+r.action%5===2;
function samples(a){
    return {...probes(a),sampled_straight:count(a,straight),straight_when_ahead:count(a,r=>ahead(r)&&straight(r)),
      mean_p:avg(a,r=>+r.p_straight),mean_adv_straight:avg(a.filter(straight),r=>+r.adv_norm),
      mean_adv_turn:avg(a.filter(r=>!straight(r)),r=>+r.adv_norm)};
}
function scores(r){
    const logits=Array.from({length:15},(_,j)=>+r['logit'+j]),max=Math.max(...logits);
    assert.equal(logits.indexOf(max),+r.action);
    const w=logits.map(v=>Math.exp(2*(v-max)));
    return {gap:max-Math.max(logits[2],logits[7],logits[12]),p:(w[2]+w[7]+w[12])/sum(w,x=>x)};
}
const live=path.join(study,'continuous');
const cases=csv(path.join(live,'cases.csv'));
assert(cases.length===4&&cases.every(continuousPass));
const obsHashes={};
const all=cases.flatMap(row=>{
    const f=path.join(study,'observations',row.case+'-observations.csv');
    const obs=csv(f);obsHashes[row.case]=hash(f);
    const t=dir=>csv(path.join(dir,'traces',row.case+'.csv'));
    const a=t(archived),b=t(live);
    assert.equal(a.length,b.length);
    const keys=Object.keys(a[0]).filter(k=>!k.startsWith('logit'));
    let at=0;const matched=[];
    for(let i=0;i<a.length;++i){
        for(const k of keys)assert.equal(a[i][k],b[i][k],row.case+' '+i+' '+k);
        if(a[i].event!=='decision')continue;
        const x=obs[at++];
        assert.equal(x.control,a[i].control);
        matched.push({...x,case:row.case,original:scores(a[i]),candidate:scores(b[i])});
    }
    assert.equal(at,2249);assert.equal(at,obs.length);return matched;
});
function swim(a){
    const stats=k=>({mean_p:avg(a,r=>r[k].p),min_gap:Math.min(...a.map(r=>r[k].gap)),
        greedy_straight:count(a,r=>r[k].gap===0)});
    return {...probes(a),original:stats('original'),candidate:stats('candidate')};
}
const metrics={steps:result.steps,selected:result.selected,elapsed_s:result.elapsed_s,
    collection_s:sum(result.batches,b=>+b.collection_s),assessment_s:sum(result.scores,b=>b.assessment_s),
    observation_hashes:obsHashes,
    train:samples(rows),interior:samples(rows.filter(r=>r.group==='interior')),
    long:swim(all),first_ahead_s:Object.fromEntries(cases.map(row=>[row.case,
        +all.find(r=>r.case===row.case&&ahead(r)).control/50])),
    long_first_115s:swim(all.filter(r=>+r.control<=5750)),
    long_after_115s:swim(all.filter(r=>+r.control>5750)),long_ahead:swim(all.filter(ahead)),
    east_at_742_4s:all.find(r=>r.case==='endurance_godot_rest'&&+r.control===37120),
    notes:['Tied and ahead compare the 80 and 240 mm point probes only. The three distant sector averages and the safety features are separate.',
        'Ahead requires strictly greater novelty than both side probes at one or both ranges.',
        'The 115 s split approximates 144 request intervals. Training and evaluation have different policies, starts and histories.',
        'All paired path, decision and physical columns match exactly at recorded precision. Probabilities use training temperature 0.5.']};
console.log(JSON.stringify(metrics,null,2));

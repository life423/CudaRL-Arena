// Exactly one exploration diagnostic for the preselected retained checkpoint.
import fs from 'node:fs';
import assert from 'node:assert/strict';
import path from 'node:path';
import {spawnSync} from 'node:child_process';
import {hash,repo,gait,motor,fixture} from './shore-boundary-run.mjs';
import {csv,continuousPass} from './publication.mjs';
const overlap=process.argv[2]==='--overlap';
const persistent=overlap||process.argv[2]==='--long-memory';
assert.equal(process.argv.length,persistent?3:2);
const study=path.join(repo,'assets/research-evidence',overlap?'pond-flexible-tail-overlap-v1':persistent?'pond-flexible-tail-long-memory-v1':'pond-flexible-tail-straight-credit-v1');
const dir=path.join(study,'data'),out=path.join(study,'continuous');
const reference=path.join(repo,'assets/research-evidence/pond-flexible-tail-pond-map-v1/split');
const read=p=>JSON.parse(fs.readFileSync(p,'utf8'));
const result=read(path.join(dir,'result.json')),step=result.selected;
assert(step>0 && step===result.scores.filter(x=>x.retained).at(-1).step);
const actor=path.join(dir,'training','actor-'+step+'.bin');
assert.equal(hash(actor),result.scores[step].fixed.actor);
const bindings=read(path.join(dir,'bindings.json')).pins;
function verify(){for(const p of bindings)assert.equal(hash(path.resolve(repo,p.file)),p.sha256);}
verify();assert(!fs.existsSync(out)&&!fs.existsSync(path.join(study,'one-choice.txt')));
const exe=path.join(repo,'build/flexible-tail/straight-credit-v1/native/Release/split_chooser_eval.exe');
const args=[gait,motor,actor,fixture(80),out,'0','--continuous-coverage'];
const inputs=[exe,...args.slice(0,4)].map(f=>({file:path.relative(repo,f),sha256:hash(f)}));
const old=read(reference+'.receipt.json');
for(const i of [1,2,4])assert.equal(old.inputs[i].sha256,inputs[i].sha256);
const start=performance.now();
const r=spawnSync(exe,args,{encoding:'utf8',cwd:repo,windowsHide:true,timeout:75000});
const receipt={inputs,step,exit:r.status,signal:r.signal,stdout:r.stdout,stderr:r.stderr,wall_s:(performance.now()-start)/1000};
fs.writeFileSync(out+'.receipt.json',JSON.stringify(receipt,null,2)+'\n',{flag:'wx'});
assert([0,1].includes(r.status),r.stderr);
verify();
const cases=csv(path.join(out,'cases.csv')),parent=csv(path.join(reference,'cases.csv'));
const overview=read(path.join(out,'summary.json'));
assert.deepEqual([overview.cases,overview.reference_cells,overview.resets,overview.optimizer_updates],[4,345,0,0]);
const comparisons=cases.map((v,i)=>{
    assert.equal(v.case,parent[i].case);
    const name=path.join('traces',v.case+'.csv');
    const rows=csv(path.join(out,name)),before=csv(path.join(reference,name));
    assert.deepEqual(rows[0],before[0]);
    const d=rows.filter(q=>q.event==='decision');
    const hist=d.filter(q=>+q.action%5===2);
    const pStraight=x=>{
        const z=Array.from({length:15},(_,j)=>+x['logit'+j]);
        const w=z.map(v=>Math.exp(2*(v-Math.max(...z))));
        return (w[2]+w[7]+w[12])/w.reduce((a,b)=>a+b);
    };
    const point=before.filter(q=>q.event==='decision');
    const splitAt=d.findIndex((q,i)=>point[i].action!==q.action);
    const prefix=splitAt<0?d.length:splitAt+1;
    const avg=a=>a.slice(0,prefix).reduce((v,q)=>v+pStraight(q),0)/prefix;
    return {case:v.case,seconds:+v.simulated_s,pass:continuousPass(v),fault:+v.fault,
        stall_s:+v.max_stall_controls/50,cells:+v.unique_cells,parent_cells:+parent[i].unique_cells,
        decisions:d.length,straight:hist.length,firstStraight:hist.length?+hist[0].time_s:null,
        common_decisions:prefix,parent_mean_p_straight:avg(point),candidate_mean_p_straight:avg(d)};
});
fs.writeFileSync(path.join(study,'comparison.json'),JSON.stringify({step,overview,comparisons},null,2)+'\n',{flag:'wx'});
console.log(JSON.stringify({step,overview,comparisons}));

import assert from 'node:assert/strict';
import { copyFileSync, constants, existsSync, mkdirSync } from 'node:fs';
import path from 'node:path';
import { execFile } from 'node:child_process';
import { promisify } from 'node:util';
import { repo, evidence, gait, motor, parent, hash } from './shore-boundary-run.mjs';

process.env.CUDARL_CHOOSER_STUDY='dual-forecast-v1';
const {study,archive,native,cohort,actorAt,save,read,main:selectionCheck}=await import('./maneuver-selection.mjs');
const execute=promisify(execFile);
const file=(...parts)=>path.join(study,...parts);
const training=file('training'),selection=file('selection');
const trainer=file('native/Release/pond_flexible_tail_rate_chooser.exe');
const starts=path.join(repo,'assets/research-evidence/pond-flexible-tail-reliable-chooser-v1/data/inputs/train-worlds.bin');
const parentSession=file('parent/session-128.bin'), protocol=path.join(archive,'selection-protocol.md');
const task=read(path.join(evidence,'data/training/result.json')).task;
const existing=read(path.join(archive,'../pond-flexible-tail-maneuver-room-v1/protected-inputs.json'));
function protect(){
    for(const entry of existing)assert.equal(hash(path.join(repo,entry.path)),entry.sha256,entry.path);
    assert.equal(hash(parentSession),'6362831E113966B6B63A036B4219ED0DCFA89C0350988485504CC5C9AB87D8CC');
    assert.equal(hash(file('parent/actor-128.bin')),hash(parent));
}
const rank=(rows,keys)=>rows.slice().sort((a,b)=>{
    for(const key of keys)if(a[key]!==b[key])return b[key]-a[key];
    return a.update-b.update;
});
const snapshot=(src,dest)=>copyFileSync(src,dest,constants.COPYFILE_EXCL);
if(!existsSync(file('parent'))){
    mkdirSync(file('parent'));
    snapshot(path.join(evidence,'data/training/session-128.bin'),parentSession);
    snapshot(parent,file('parent/actor-128.bin'));
}
protect();
if(!existsSync(file('preflight'))){
    await execute(trainer,['inspect-fork',gait,motor,starts,file('preflight'),'1','60','0',parentSession,task,'35'],
        {cwd:repo,windowsHide:true,timeout:65000});
}
for(const name of ['parent-import','input-expansion','maneuver-inputs','distant-senses'])
    assert(read(file('preflight',name+'.json')).pass,name);
mkdirSync(selection);
const bindings=[native,trainer,parentSession,parent,gait,motor,starts,protocol];
save(path.join(selection,'candidate-bindings.json'),bindings.map(p=>({path:path.relative(repo,p),sha256:hash(p)})));
const reference=await cohort('screen',0);
save(path.join(selection,'parent-screen.json'),reference);
await selectionCheck('equivalence');
const scores=[];
let rejected=0;
for(let u=8;u<=32;u+=8){
    const args=[u===8?'fork':'resume',gait,motor,starts,training,'32','900','0'];
    if(u===8)args.push(parentSession,task,'35');
    const block=file('block-'+u);mkdirSync(block);
    const begin=performance.now();
    console.log('Starting CUDA block ending at +'+u);
    let result;
    try {result=await execute(trainer,args,{cwd:repo,windowsHide:true,timeout:910000});}
    catch(e){save(path.join(block,'receipt.json'),{args,code:e.code,stderr:e.stderr,stdout:e.stdout,wall_s:(performance.now()-begin)/1000});throw e;}
    save(path.join(block,'receipt.json'),{args,...result,wall_s:(performance.now()-begin)/1000});
    const r=read(path.join(training,'result.json'));
    assert.equal(r.updates_completed,u);assert.equal(r.samples,8192*u);
    assert.equal(r.depth_samples.reduce((n,d)=>n+d.transitions,0),r.samples);
    for(const log of ['updates.csv','regions.csv','maneuver-rewards.csv'])
        snapshot(path.join(training,(u===8?'':'resume-')+log),path.join(block,log));
    for(const name of ['result.json','latest.checkpoint','budget.checkpoint'])
        snapshot(path.join(training,name),path.join(block,name));
    const score=await cohort('screen',u);
    score.discard=reference.interior-score.interior>=2 || !score.weaker || reference.shore-score.shore>=4;
    save(path.join(block,'score.json'),score);scores.push(score);
    console.log('Screen',JSON.stringify(score));
    rejected=score.discard?rejected+1:0;
    if(rejected===2)break;
}
protect();
save(path.join(selection,'short-scores.json'),scores);
const shortlist=rank(scores.filter(r=>!r.discard),['interior','weaker','shore','exits','interior_cells']).slice(0,2);
const long=[];
if(shortlist.length){
    const referenceLong=await cohort('long',0);
    save(path.join(selection,'parent-long.json'),referenceLong);
    for(const {update} of shortlist){
        const s=await cohort('long',update);
        s.discard=s.interior<referenceLong.interior || !s.weaker;long.push(s);
    }
}
save(path.join(selection,'long-scores.json'),long);
const eligible=rank(long.filter(r=>!r.discard),['interior','retained_interior','weaker','shore','exits','worst_interior_ratio','interior_cells']);
const chosen=eligible[0]??{update:null,reason:'No checkpoint retained the independent selection requirements.'};
if(chosen.update!==null)assert.equal(hash(actorAt(chosen.update)),chosen.actor_sha256);
save(path.join(selection,'selected.json'),chosen);console.log('Frozen selection',JSON.stringify(chosen));

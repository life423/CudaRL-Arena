import assert from 'node:assert/strict';
import {execFile} from 'node:child_process';
import {promisify} from 'node:util';
import {mkdirSync,copyFileSync,constants} from 'node:fs';
import path from 'node:path';
import {repo,gait,motor,parent,hash,evaluate} from './shore-boundary-run.mjs';
import {csv,stallPass} from './publication.mjs';

process.env.CUDARL_CHOOSER_STUDY='shore-practice-v1';
const {study,archive,native,read,save,depths,actorAt}=await import('./maneuver-selection.mjs');
const previous=path.join(archive,'../pond-flexible-tail-dual-forecast-v1/data');
const session=path.join(study,'start-8.bin'),original=path.join(previous,'block-8/actor.bin');
const imported=path.join(study,'preflight/parent-actor.bin');
const train=path.join(study,'native/Release/pond_flexible_tail_rate_chooser.exe');
const worlds=path.join(repo,'assets/research-evidence/pond-flexible-tail-reliable-chooser-v1/data/inputs/train-worlds.bin');
const training=path.join(study,'training'),selection=path.join(study,'selection');
const copy=(a,b)=>copyFileSync(a,b,constants.COPYFILE_EXCL);
const task='ee8c1f61b9e0f1d4a50cc23efd933b4bb0b3c94e11df4cebabd75d25fc6dc8f0';
const protectedFiles=read(path.join(archive,'../pond-flexible-tail-maneuver-room-v1/protected-inputs.json'));
const verify=()=>{
    for(const f of protectedFiles)assert.equal(hash(path.join(repo,f.path)),f.sha256,f.path);
    assert.equal(hash(session),hash(path.join(previous,'selected-session.bin')));
    assert.equal(hash(original),'DC0611DAE7E94604680B13A207527D9B8C057906386B05CD651E9C4A9C437B1B');
};
const execute=promisify(execFile);
const safe=r=>r.pass==='1' && r.fault==='0' && +r.min_clearance_mm>0 && stallPass(r);
async function screen(label,actor){
    const rows={};
    for(const [name,mode,seed] of [['tangent','--tangent-screen',0x6c11261b],['open','--maneuver-screen',0x6D4E126B]]){
        rows[name]=(await Promise.all(depths.map(async mm=>{
            const out=path.join(selection,label,name,String(mm));
            await evaluate(actor,mm,out,mode,seed,110,native);
            if(label!=='original'){
                const a=path.join(out,'starts.csv'),b=path.join(selection,'original',name,String(mm),'starts.csv');
                assert.equal(hash(a),hash(b));
            }
            return csv(path.join(out,'cases.csv'));
        }))).flat();
    }
    const tangent=rows.tangent.filter(safe),sustained=tangent.filter(r=>+r.longest_moving_near_s>=15);
    const interior=rows.open.filter(r=>r.suite==='interior' && safe(r));
    const score={label,actor_sha256:hash(actor),interior:interior.length,
        interior_cells:interior.reduce((n,r)=>n+(+r.unique_cells),0),
        approach:rows.open.filter(r=>r.suite!=='interior'&&safe(r)).length,tangent:tangent.length,
        sustained:sustained.length,depths:depths.map(mm=>sustained.filter(r=>+r.depth_mm===mm).length),
        longest:Math.max(...rows.tangent.map(r=>+r.longest_moving_near_s)),
        safe_exits:tangent.filter(r=>+r.first_exit_s>=0).length,
        signs:new Set(sustained.map(r=>r.case.endsWith('_ccw')?'ccw':'cw')).size};
    save(path.join(selection,label,'score.json'),score);
    console.log(JSON.stringify(score));
    return score;
}
verify();
mkdirSync(selection);
const bindings=[native,train,session,original,parent,motor,gait,worlds,path.join(archive,'selection-protocol.md')];
save(path.join(selection,'candidate-bindings.json'),bindings.map(f=>({path:path.relative(repo,f),sha256:hash(f)})));
const reference=await screen('original',original);
await screen('initial',imported);
let rejected=0;
const eligible=[];
for(let u=4;u<=16;u+=4){
    const block=path.join(study,'block-'+u);mkdirSync(block);
    const args=[u===4?'fork':'resume',gait,motor,worlds,training,'16','900','0'];
    if(u===4)args.push(session,task,'65');
    console.log('Starting CUDA PPO block through update '+u);
    const start=performance.now();
    let result;
    try{result=await execute(train,args,{cwd:repo,windowsHide:true,timeout:910000});}
    catch(e){save(path.join(block,'receipt.json'),{args,wall_s:(performance.now()-start)/1000,code:e.code,stdout:e.stdout,stderr:e.stderr});throw e;}
    save(path.join(block,'receipt.json'),{args,wall_s:(performance.now()-start)/1000,...result});
    const r=read(path.join(training,'result.json'));
    assert.equal(r.updates_completed,u);assert.equal(r.samples,8192*u);
    assert.equal(r.depth_samples.reduce((n,d)=>n+d.transitions,0),r.samples);
    for(const name of ['updates.csv','lessons.csv','maneuver-rewards.csv'])copy(path.join(training,(u===4?'':'resume-')+name),path.join(block,name));
    for(const name of ['result.json','latest.checkpoint'])copy(path.join(training,name),path.join(block,name));
    const s=await screen('update-'+u,actorAt(u));
    const bad=s.interior<reference.interior || reference.approach-s.approach>=4;
    rejected=bad?rejected+1:0;
    if(!bad && s.interior===6 && s.depths.every(Boolean) && s.signs===2)eligible.push({...s,update:u});
    if(rejected===2)break;
}
eligible.sort((a,b)=>b.sustained-a.sustained||b.tangent-a.tangent||b.approach-a.approach||b.interior_cells-a.interior_cells||a.update-b.update);
const choice=eligible[0]??{update:null,reason:'No checkpoint passed the sustained tangent and open-water screens together.'};
save(path.join(selection,'selected.json'),choice);
verify();
await import('./maneuver-final.mjs');

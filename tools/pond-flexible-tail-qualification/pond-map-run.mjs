// Native deterministic endurance tests only. No chooser interventions or optimizer.
import fs from 'node:fs';
import path from 'node:path';
import {spawnSync} from 'node:child_process';
import assert from 'node:assert/strict';
import {repo,hash,motor,gait,fixture} from './shore-boundary-run.mjs';
import {csv,continuousPass} from './publication.mjs';

const read=p=>JSON.parse(fs.readFileSync(p,'utf8'));
const root=path.join(repo,'assets/research-evidence');
const study=path.join(root,'pond-flexible-tail-pond-map-v1');
const split=path.join(root,'pond-flexible-tail-split-chooser-v1/split');
const live=path.dirname(motor);
const manifest=read(path.join(live,'exploration-deployment.json'));
const candidate=path.join(split,'training/actor-2.bin');
const godot=path.join(live,manifest.active_chooser_file);
const pins=[...manifest.files,{path:path.relative(repo,candidate),sha256:read(path.join(split,'step-2.json')).fixed.actor}];
function verify(){
    assert.equal(manifest.motor_update,88);
    assert.equal(manifest.active_chooser_file,'exploration-chooser-appended-16.bin');
    assert.equal(hash(candidate),'E928F695ED69E48EE1F1C0FF57F5A12551F3A70F59E61E158DB503125052B0A0');
    for(const pin of pins)assert.equal(hash(path.join(repo,pin.path)),pin.sha256,pin.path);
    assert(!fs.existsSync(path.join(study,'one-choice.txt')));
}
verify();
fs.mkdirSync(study);
for(const [id,actor,bin] of [['split',candidate,'split_chooser_eval'],['godot',godot,'pond_flexible_tail_rate_evaluate']]){
    const dest=path.join(study,id);
    const exe=path.join(repo,'build/flexible-tail/pond-map-v1',id+'-native/Release',bin+'.exe');
    const args=[gait,motor,actor,fixture(80),dest,'0','--continuous-coverage'];
    const files=[exe,...args.slice(0,4),path.join(repo,'tools/pond-flexible-tail-chooser/rate-evaluate.cpp')];
    const inputs=files.map(file=>({file:path.relative(repo,file),sha256:hash(file)}));
    const start=performance.now();
    const r=spawnSync(exe,args,{cwd:repo,windowsHide:true,encoding:'utf8',timeout:75000});
    const receipt={id,inputs,exit:r.status,error:r.error?.message,signal:r.signal,stdout:r.stdout,stderr:r.stderr,
        wall_s:(performance.now()-start)/1000};
    fs.writeFileSync(dest+'.receipt.json',JSON.stringify(receipt,null,2)+'\n',{flag:'wx'});
    verify();
    if(r.error)throw r.error;
    assert([0,1].includes(r.status),r.stderr);
    const result=read(path.join(dest,'summary.json')),rows=csv(path.join(dest,'cases.csv'));
    assert.equal(r.status,result.pass?0:1);
    assert.deepEqual([result.cases,result.horizon_s,result.optimizer_updates,result.resets],[4,1800,0,0]);
    for(const r of rows)assert(+r.fault>0||+r.simulated_s===1800,'Partial simulation');
    console.log(id,result,rows.map(r=>[r.case,+r.unique_cells,+r.simulated_s,+r.max_stall_controls,continuousPass(r)]));
}

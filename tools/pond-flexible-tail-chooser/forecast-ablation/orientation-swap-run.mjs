import fs from 'node:fs';
import path from 'node:path';
import {execFile} from 'node:child_process';
import {promisify} from 'node:util';
import {fixture,gait,motor,hash} from '../../pond-flexible-tail-qualification/shore-boundary-run.mjs';
const run=promisify(execFile), base='assets/research-evidence/pond-flexible-tail-sweep-v1/qualified',out='assets/research-evidence/pond-flexible-tail-orientation-swap-v1';
const exe='build/flexible-tail/orientation-swap-v1/inspect.exe', study=JSON.parse(fs.readFileSync(base+'/design.json')), prior=JSON.parse(fs.readFileSync(base+'/run.json'));
const pinned=study.bindings.filter(p=>p.file.endsWith('.bin'));
pinned.push({file:base+'/calibration/beat.txt',sha256:prior.calibrationHash});
const actor=pinned.find(p=>p.file.endsWith('actor-1.bin')).file;
const cases=[];
for(const c of study.cases){
    const file=path.join(base,c.name,'windows.csv');pinned.push({file,sha256:hash(file)});
    const [head,...rows]=fs.readFileSync(file,'utf8').trim().split(/\r?\n/);const keys=head.split(',');
    for(const line of rows){
        const values=line.split(',').map(Number);const r=Object.fromEntries(keys.map((k,i)=>[k,values[i]]));
        if(r.fault===2 && r.current_mm<=0 && r.sweep_mm>0 && r.tick===3 && r.action%5===3 && !r.pulse)cases.push({...c,...r,id:[c.name,r.tick,r.action,r.pulse].join('_')});
    }
}
if(cases.length!==5)throw Error('Disagreement set mismatch');
pinned.push(...[exe, 'tools/pond-flexible-tail-chooser/forecast-ablation/orientation-swap.cpp.inc'].map(file=>({file,sha256:hash(file)})));
function verify(){for(const p of pinned)if(hash(p.file)!==p.sha256)throw Error('Changed input '+p.file);}
verify();fs.mkdirSync(out,{recursive:true});fs.writeFileSync(out+'/design.json',JSON.stringify({cases,pinned,comparison:"unchanged beat at actual and forecast COM, rigidly align its head axis to recorded body quaternion",beat_window:"last complete measured positive-to-positive root cycle",guard_threshold_mm:0,timeout_s:20},null,2),{flag:'wx'});
const receipts=[];let next=0;
async function worker(){while(next<cases.length){
    const c=cases[next++], started=performance.now();
    const env={...process.env,DIAG_TICK:String(c.tick),DIAG_ACTION:String(c.action),DIAG_PULSE:String(c.pulse),DIAG_STEPS:String(c.steps),DIAG_CURRENT:String(c.current_mm),DIAG_SWEEP:String(c.sweep_mm)};
    try{
        const {stdout}=await run(exe,[gait,motor,actor,fixture(c.depth),path.join(out,c.id),c.seed,String(c.depth),String(c.family),String(c.sign)],{timeout:20000,env,windowsHide:true});
        receipts.push({id:c.id,ok:true,seconds:(performance.now()-started)/1000,stdout});
    }catch(e){receipts.push({id:c.id,ok:false,seconds:(performance.now()-started)/1000,error:e.message});}
}}
const start=performance.now();await Promise.all([worker(),worker(),worker(),worker()]);verify();
fs.writeFileSync(out+'/run.json',JSON.stringify({wall_s:(performance.now()-start)/1000,receipts,weights_verified:true,optimizer_updates:0},null,2),{flag:'wx'});console.log(receipts.filter(r=>!r.ok));if(receipts.some(r=>!r.ok))process.exitCode=1;

import fs from 'node:fs';
import path from 'node:path';
import {execFile} from 'node:child_process';
import {promisify} from 'node:util';
import {fixture,gait,motor,hash} from '../../pond-flexible-tail-qualification/shore-boundary-run.mjs';
const run=promisify(execFile), base='assets/research-evidence/pond-flexible-tail-sweep-v1/qualified',out='assets/research-evidence/pond-flexible-tail-causal-clock-v1';
const exe='build/flexible-tail/causal-clock-v1/sweep.exe';
const study=JSON.parse(fs.readFileSync(base+'/design.json')), prior=JSON.parse(fs.readFileSync(base+'/run.json'));
const pins=study.bindings.filter(p=>p.file.endsWith('.bin'));
pins.push({file:base+'/calibration/beat.txt',sha256:prior.calibrationHash});
const actor=pins.find(p=>p.file.endsWith('actor-1.bin')).file;
const cases=[];
for(const c of study.cases){
    const file=path.join(base,c.name,'windows.csv');pins.push({file,sha256:hash(file)});
    cases.push({...c,id:'prior-'+c.name},{...c,seed:'0x20261217',id:'fresh-'+c.name});
}
for(const file of [exe,out+'/protocol.md','tools/pond-flexible-tail-chooser/forecast-ablation/causal-clock.cpp.inc'])pins.push({file,sha256:hash(file)});
function verify(){for(const p of pins)if(hash(p.file)!==p.sha256)throw Error('Changed input '+p.file);}
verify();fs.writeFileSync(out+'/design.json',JSON.stringify({cases,pins,timeout_s:20},null,2),{flag:'wx'});
const receipts=[];let next=0;
async function worker(){while(next<cases.length){
    const c=cases[next++],start=performance.now();
    try{
        const {stdout}=await run(exe,[gait,motor,actor,fixture(c.depth),path.join(out,c.id),c.seed,String(c.depth),String(c.family),String(c.sign)],{timeout:20000,windowsHide:true});
        receipts.push({id:c.id,ok:true,wall_s:(performance.now()-start)/1000,stdout});
    }catch(e){receipts.push({id:c.id,ok:false,error:e.message,wall_s:(performance.now()-start)/1000});}
}}
const start=performance.now();await Promise.all(Array.from({length:4},worker));verify();
fs.writeFileSync(out+'/run.json',JSON.stringify({receipts,elapsed_s:(performance.now()-start)/1000,optimizer_updates:0,weights_verified:true},null,2),{flag:'wx'});
console.log(receipts.filter(r=>!r.ok));if(receipts.some(r=>!r.ok))process.exitCode=1;

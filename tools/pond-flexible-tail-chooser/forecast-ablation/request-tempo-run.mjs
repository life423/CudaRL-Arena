import fs from 'node:fs';
import path from 'node:path';
import {execFile} from 'node:child_process';
import {promisify} from 'node:util';
import {fixture,gait,motor,hash} from '../../pond-flexible-tail-qualification/shore-boundary-run.mjs';
const run=promisify(execFile),base='assets/research-evidence/pond-flexible-tail-causal-clock-v1',out='assets/research-evidence/pond-flexible-tail-request-tempo-v1';
const exe='build/flexible-tail/request-tempo-v1/tempo.exe',stage=process.argv[2];
const study=JSON.parse(fs.readFileSync(base+'/design.json'));
const pins=study.pins.filter(p=>p.file.endsWith('.bin')||p.file.endsWith('beat.txt'));
const actor=pins.find(p=>p.file.endsWith('actor-1.bin')).file;
const cases=[];
if(stage==='cal'||stage==='validation'){
 if(stage==='validation')pins.push({file:out+'/frequencies.txt',sha256:fs.readFileSync(out+'/fit.sha256','utf8').trim()});
 for(let i=0;i<2;++i)for(const depth of [72,75,80])for(const sign of [-1,1]){
    const seed=(stage==='cal'?0x122601:0x122701)+i;
    cases.push({id:[stage,i,depth,sign].join('-'),seed:String(seed),depth,family:stage==='cal'?3:4,sign});
 }
}else if(stage==='shore'){
 const result=JSON.parse(fs.readFileSync(out+'/open-results.json'));
 if(!result.advance)throw Error('Open-water gate failed');
 pins.push({file:out+'/frequencies.txt',sha256:fs.readFileSync(out+'/fit.sha256','utf8').trim()});
 for(const c of study.cases.filter(c=>c.id.startsWith('prior-'))){
    const file=path.join(base,c.id,'windows.csv');pins.push({file,sha256:hash(file)});
    cases.push(c,{...c,seed:'0x20261223',id:'fresh-'+c.name});
 }
}else throw Error('Specify cal, validation or shore');
for(const file of [exe,out+'/protocol.md','tools/pond-flexible-tail-chooser/forecast-ablation/request-tempo.cpp.inc'])pins.push({file,sha256:hash(file)});
function verify(){for(const p of pins)if(hash(p.file)!==p.sha256)throw Error('Changed input '+p.file);}
verify();fs.writeFileSync(out+'/'+stage+'-design.json',JSON.stringify({cases,pins,timeout_s:20},null,2),{flag:'wx'});
const receipts=[];let next=0;
async function worker(){while(next<cases.length){
 const c=cases[next++],start=performance.now();
 try{const {stdout}=await run(exe,[gait,motor,actor,fixture(c.depth),path.join(out,c.id),c.seed,String(c.depth),String(c.family),String(c.sign)],{timeout:20000,windowsHide:true});
 receipts.push({id:c.id,ok:true,wall_s:(performance.now()-start)/1000,stdout});}
 catch(e){receipts.push({id:c.id,ok:false,wall_s:(performance.now()-start)/1000,error:e.message});}
}}
const start=performance.now();await Promise.all(Array.from({length:4},worker));verify();
fs.writeFileSync(out+'/'+stage+'-run.json',JSON.stringify({receipts,elapsed_s:(performance.now()-start)/1000,optimizer_updates:0,weights_verified:true},null,2),{flag:'wx'});
console.log(receipts.filter(r=>!r.ok));if(receipts.some(r=>!r.ok))process.exitCode=1;

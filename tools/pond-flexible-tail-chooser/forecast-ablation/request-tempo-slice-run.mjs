import fs from 'node:fs';
import {execFile} from 'node:child_process';
import {promisify} from 'node:util';
import {fixture,gait,motor,hash} from '../../pond-flexible-tail-qualification/shore-boundary-run.mjs';
const run=promisify(execFile),out='assets/research-evidence/pond-flexible-tail-request-tempo-v1';
const design=JSON.parse(fs.readFileSync(out+'/shore-design.json')),attempt=JSON.parse(fs.readFileSync(out+'/shore-run.json'));
const exe='build/flexible-tail/request-tempo-v1/tempo-slice.exe';
const pins=[...design.pins,...[exe,'build/flexible-tail/request-tempo-v1/tempo-slice.cpp'].map(file=>({file,sha256:hash(file)}))];
const actor=pins.find(p=>p.file.endsWith('actor-1.bin')).file;
function verify(){for(const p of pins)if(hash(p.file)!==p.sha256)throw Error('Changed input '+p.file);}
verify();
const jobs=[];
for(const r of attempt.receipts.filter(r=>!r.ok)){
 if(!r.id.startsWith('fresh-')||r.wall_s<19.9||fs.statSync(out+'/'+r.id+'/windows.csv').size)throw Error('Unexpected failure '+r.id);
 for(let group=0;group<5;++group)jobs.push({c:design.cases.find(c=>c.id===r.id),group});
}
fs.mkdirSync(out+'/slices');fs.writeFileSync(out+'/slices/design.json',JSON.stringify({jobs,pins,timeout_s:20},null,2));
let next=0;const receipts=[];
async function worker(){while(next<jobs.length){
 const {c,group}=jobs[next++];const id=c.id+'-g'+group,start=performance.now();
 try{const {stdout}=await run(exe,[gait,motor,actor,fixture(c.depth),out+'/slices/'+id,c.seed,String(c.depth),String(c.family),String(c.sign)],{timeout:20000,env:{...process.env,TEMPO_ACTION_GROUP:String(group)},windowsHide:true});
 receipts.push({id,fixture:c.id,group,ok:true,stdout,seconds:(performance.now()-start)/1000});}
 catch(e){receipts.push({id,fixture:c.id,group,ok:false,error:e.message,seconds:(performance.now()-start)/1000});}
}}
const start=performance.now();await Promise.all(Array.from({length:4},worker));verify();
fs.writeFileSync(out+'/slices/run.json',JSON.stringify({receipts,elapsed_s:(performance.now()-start)/1000,weights_verified:true,optimizer_updates:0},null,2));
console.log(receipts.filter(r=>!r.ok));if(receipts.some(r=>!r.ok))process.exitCode=1;

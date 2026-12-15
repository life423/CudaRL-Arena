import fs from 'node:fs';
import path from 'node:path';
import {execFile} from 'node:child_process';
import {promisify} from 'node:util';
import {fixture,gait,motor,hash} from '../../pond-flexible-tail-qualification/shore-boundary-run.mjs';
const run=promisify(execFile);
const out='assets/research-evidence/pond-flexible-tail-sweep-v1';
const exe='build/flexible-tail/sweep-native-v1/sweep.exe';
const old=JSON.parse(fs.readFileSync('assets/research-evidence/pond-flexible-tail-forecast-fresh-v1/design.json'));
const actor=old.bound.find(x=>x.file.endsWith('actor-1.bin')).file;
const here='tools/pond-flexible-tail-chooser/forecast-ablation/';
const bindings=[...old.bound,...[exe,out+'/protocol.md',here+'sweep-native.cpp.inc',here+'sweep-build.ps1',here+'sweep-run.mjs'].map(file=>({file,sha256:hash(file)}))];
function verify(){for(const p of bindings)if(hash(p.file)!==p.sha256)throw Error('Changed: '+p.file);}
const cases=[];
for(const depth of [72,75,80])for(const [family,kind] of ['approach','parallel','departure'].entries())for(const sign of [-1,1]){
    cases.push({seed:'0x20261231',depth,family,sign,name:[depth,kind,sign<0?'cw':'ccw'].join('-')});
}
verify();
fs.writeFileSync(out+'/design.json',JSON.stringify({cases,bindings,timeout_s:20},null,2),{flag:'wx'});
const receipts=[];
async function task(c){
    const start=performance.now();
    const args=[gait,motor,actor,fixture(c.depth),path.join(out,c.name),c.seed,String(c.depth),String(c.family),String(c.sign)];
    try{
        const {stdout}=await run(exe,args,{timeout:20000,windowsHide:true});
        receipts.push({name:c.name,wall_s:(performance.now()-start)/1000,stdout,ok:true});
    }catch(e){receipts.push({name:c.name,wall_s:(performance.now()-start)/1000,ok:false,error:e.message});}
}
const start=performance.now(); let next=0;
async function worker(){while(next<cases.length)await task(cases[next++]);}
await Promise.all(Array.from({length:4},worker));verify();
fs.writeFileSync(out+'/run.json',JSON.stringify({wall_s:(performance.now()-start)/1000,receipts,protected_inputs_verified:true,optimizer_updates:0},null,2),{flag:'wx'});
console.log(JSON.stringify(receipts.filter(r=>!r.ok)));

import fs from 'node:fs';
import path from 'node:path';
import {execFile} from 'node:child_process';
import {promisify} from 'node:util';
import {fixture,gait,motor,hash,repo} from '../../pond-flexible-tail-qualification/shore-boundary-run.mjs';
const run=promisify(execFile);
const out='assets/research-evidence/pond-flexible-tail-forecast-fresh-v1';
const old=JSON.parse(fs.readFileSync('assets/research-evidence/pond-flexible-tail-forecast-ablation-v1/80-ccw/run.json'));
const exe='build/flexible-tail/forecast-fresh-v1/fresh.exe';
const actor=old.protectedFiles.find(x=>x.file.endsWith('actor-1.bin')).file;
const local='tools/pond-flexible-tail-chooser/forecast-ablation/';
const bound=[...old.protectedFiles,...old.bindings.filter(x=>!x.file.endsWith('.exe')), ...[exe,out+'/protocol.md',local+'fresh.cpp',local+'fresh-build.ps1',local+'fresh-run.mjs','build/flexible-tail/forecast-ablation-v1/rl/flexible_tail_dual_forecast.h',...[72,75,80].map(d=>path.relative(repo,fixture(d)))].map(file=>({file,sha256:hash(file)}))];
function verify(){for(const p of bound)if(hash(p.file)!==p.sha256)throw Error('Input changed: '+p.file);}
const cases=[];
for(const seed of ['0x20261201','0x20261202'])for(const depth of [72,75,80])for(const [family,kind] of ['approach','parallel','departure'].entries())for(const sign of [-1,1]){
    const name=[seed,depth,kind,sign<0?'cw':'ccw'].join('-');
    cases.push({seed,depth,family,kind,sign,name});
}
verify();
fs.writeFileSync(out+'/design.json',JSON.stringify({cases,bound},null,2),{flag:'wx'});
let next=0;
async function worker(){
    while(next<cases.length){
        const c=cases[next++], dir=path.join(out,c.name), start=performance.now();
        const args=[gait,motor,actor,fixture(c.depth),dir,c.seed,String(c.depth),String(c.family),String(c.sign)];
        try{
            const {stdout}=await run(exe,args,{windowsHide:true,timeout:60000});
            fs.writeFileSync(dir+'/receipt.json',JSON.stringify({fixture:c,wall_s:(performance.now()-start)/1000,stdout,code:0}),{flag:'wx'});
        }catch(e){
            fs.writeFileSync(out+'/'+c.name+'.error.json',JSON.stringify({fixture:c,message:e.message,stderr:e.stderr,code:e.code,signal:e.signal}));
        }
    }
}
const began=performance.now();
await Promise.all(Array.from({length:6},worker));
verify();
const errors=fs.readdirSync(out).filter(f=>f.endsWith('.error.json'));
fs.writeFileSync(out+'/run.json',JSON.stringify({wall_s:(performance.now()-began)/1000,planned:cases.length,errors,optimizer_updates:0,bindings_verified:true},null,2),{flag:'wx'});
console.log('Finished:',cases.length-errors.length,'of',cases.length,'fixtures');
if(errors.length)process.exitCode=1;

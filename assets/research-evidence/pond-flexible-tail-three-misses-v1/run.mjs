import fs from 'node:fs';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {execFile} from 'node:child_process';
import {promisify} from 'node:util';
import {gait,motor,fixture,hash} from '../../../tools/pond-flexible-tail-qualification/shore-boundary-run.mjs';
const out=path.dirname(fileURLToPath(import.meta.url));
const old=path.join(out,'../pond-flexible-tail-request-tempo-v1');
const design=JSON.parse(fs.readFileSync(old+'/shore-design.json'));
const inputs=design.pins.filter(p=>p.file.endsWith('.bin'));
const exe=path.join(out,'build/probe.exe');
const actor=inputs.find(p=>p.file.endsWith('actor-1.bin')).file;
function verify(){for(const p of inputs)if(hash(p.file)!==p.sha256)throw Error(p.file);}
verify();
const jobs=[];
for(const c of design.cases)for(const tick of [1,3])for(let group=0;group<3;++group){
 jobs.push({c,tick,group,id:c.id+'-t'+tick+'-s'+group});
}
jobs.sort((a,b)=>Number(b.c.id.startsWith('fresh'))-Number(a.c.id.startsWith('fresh')));
const receipts=path.join(out,'commands.jsonl');
let next=0;const failed=[];
const cmd=promisify(execFile);
async function worker(){
 while(next<jobs.length){
  const {c,tick,group,id}=jobs[next++];
  const dir=path.join(out,'branches',id);
  const expected=[];
  for(let a=group*5;a<group*5+5;++a)for(let p=0;p<(a%5===2?1:2);++p)expected.push(path.join(dir,a+'-'+p+'.csv'));
  if(expected.every(f=>fs.existsSync(f)))continue;
  const args=[gait,motor,actor,fixture(c.depth),dir,c.seed,String(c.depth),String(c.family),String(c.sign)];
  const env={FORK_TICK:String(tick),SPEED_GROUP:String(group)};
  const start=performance.now();let error=null;
  try {await cmd(exe,args,{timeout:20000,windowsHide:true,env:{...process.env,...env}});
   if(!expected.every(f=>fs.existsSync(f)))throw Error('Missing branch');
  }catch(e){error={code:e.code,signal:e.signal,killed:e.killed,message:e.stderr||e.message};failed.push(id);}
  fs.appendFileSync(receipts,JSON.stringify({id,exe,args,env,timeout_ms:20000,elapsed_s:(performance.now()-start)/1000,error})+'\n');
 }
}
fs.mkdirSync(path.join(out,'branches'),{recursive:true});
fs.writeFileSync(path.join(out,'bindings.json'),JSON.stringify({inputs,exe_sha256:hash(exe),build_source_sha256:hash(path.join(out,'build/probe.cpp'))},null,2));
await Promise.all(Array.from({length:4},worker));verify();console.log({failed});if(failed.length)process.exitCode=1;

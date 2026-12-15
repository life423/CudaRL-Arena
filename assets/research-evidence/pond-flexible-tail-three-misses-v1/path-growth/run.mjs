import fs from 'node:fs';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {execFileSync} from 'node:child_process';
import {createHash} from 'node:crypto';
const dir=path.dirname(fileURLToPath(import.meta.url)), old=path.resolve(dir,'..');
const bindings=JSON.parse(fs.readFileSync(old+'/bindings.json'));
function verify(){for(const p of bindings.inputs){
 if(createHash('sha256').update(fs.readFileSync(p.file)).digest('hex').toUpperCase()!==p.sha256)throw Error('Input hash mismatch '+p.file);
}}
verify();
const receipts=fs.readFileSync(old+'/commands.jsonl','utf8').trim().split('\n').map(x=>JSON.parse(x));
for(const [id,action,pulse,step] of [['fresh-72-departure-ccw-t1-s2',11,0,18870],['fresh-80-departure-ccw-t1-s0',1,0,18873],['fresh-80-parallel-ccw-t1-s0',4,1,18313]]){
 const sub=path.join(dir,id);
 if(fs.existsSync(sub+'/receipt.json'))continue;
 const {args}=receipts.find(x=>x.id===id&&!x.error);
 args[4]=sub;const exe=path.join(dir,'build/growth.exe');
 const env={ACTION:String(action),PULSE:String(pulse),STOP_STEP:String(step)};
 const start=performance.now();
 const stdout=execFileSync(exe,args,{env:{...process.env,...env},timeout:20000,windowsHide:true,encoding:'utf8'});
 fs.writeFileSync(sub+'/receipt.json',JSON.stringify({exe,args,env,timeout_ms:20000,elapsed_s:(performance.now()-start)/1000,stdout},null,2));
}
verify();

import assert from 'node:assert/strict';
import path from 'node:path';
import {readFileSync,writeFileSync,existsSync} from 'node:fs';
import {execFile} from 'node:child_process';
import {promisify} from 'node:util';
import {repo,gait,motor,hash} from './shore-boundary-run.mjs';
const study=path.join(repo,'assets/research-evidence/pond-flexible-tail-request-diagnostic-v1');
const old=path.join(study,'../pond-flexible-tail-request-selection-v1/data');
const bindings=JSON.parse(readFileSync(path.join(old,'bindings.json')));
const verify=()=>{for(const f of bindings)assert.equal(hash(path.resolve(repo,f.file)),f.sha256);};
const native=path.join(repo,'build/flexible-tail/request-diagnostic-v1/native/Release');
const mode=process.argv[2];assert(['replay','forks'].includes(mode));
const exe=path.join(native,mode==='replay'?'request_replay.exe':'request_forks.exe');
const dir=path.join(study,'replay'),list=path.join(study,'states.txt');
const inputs=mode==='replay'?[gait,motor,path.join(old,'../../pond-flexible-tail-reliable-chooser-v1/data/inputs/train-worlds.bin'),
    path.join(old,'training/checkpoints/session-0.bin'),path.join(old,'training/actor-1.bin'),list]:[gait,motor,list,dir,path.join(old,'training/actor-1.bin')];
const receipt=path.join(study,mode+'.receipt.json');assert(!existsSync(receipt));
verify();const begin=performance.now();
const protectedFiles=[...bindings.map(b=>path.resolve(repo,b.file)),...['actor-0.bin','actor-1.bin','checkpoints/session-0.bin','checkpoints/session-1.bin','request-decisions-1.csv'].map(f=>path.join(old,'training',f))];
const bound=[...new Set([exe,list,...protectedFiles])].map(f=>({file:path.relative(repo,f),sha256:hash(f)}));
try {
    const r=await promisify(execFile)(exe,[...inputs,mode==='replay'?dir:path.join(study,'forks')],{cwd:repo,windowsHide:true,timeout:mode==='replay'?400000:180000});
    writeFileSync(receipt,JSON.stringify({bound,...r,seconds:(performance.now()-begin)/1000},null,2),{flag:'wx'});
    console.log(r.stdout);
}finally{for(const b of bound)assert.equal(hash(path.resolve(repo,b.file)),b.sha256);}

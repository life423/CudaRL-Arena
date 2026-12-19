import assert from 'node:assert/strict';
import path from 'node:path';
import {mkdirSync,readFileSync,writeFileSync,copyFileSync,constants} from 'node:fs';
import {execFile} from 'node:child_process';
import {promisify} from 'node:util';
import {repo,evidence,gait,motor,parent,hash} from './shore-boundary-run.mjs';

const execute=promisify(execFile);
const study=path.join(repo,'build/flexible-tail/credit-window-v1');
const archive=path.join(repo,'assets/research-evidence/pond-flexible-tail-credit-window-v1');
const data=path.join(archive,'data');
const trainer=path.join(study,'native/Release/pond_flexible_tail_rate_chooser.exe');
const session=path.join(evidence,'data/training/session-128.bin');
const starts=path.join(repo,'assets/research-evidence/pond-flexible-tail-reliable-chooser-v1/data/inputs/train-worlds.bin');
const read=file=>JSON.parse(readFileSync(file,'utf8'));
const ledger=read(path.join(archive,'../pond-flexible-tail-maneuver-room-v1/protected-inputs.json'));
const deployment=read(path.join(repo,'flexible-tail-preview/live_data/exploration-deployment.json'));
const selected=path.join(archive,'../pond-flexible-tail-dual-forecast-v1/data/selected-session.bin');
const protectedInputs=[...ledger,...deployment.files,{path:selected,sha256:hash(selected)}];
const verify=()=>{for(const file of protectedInputs)assert.equal(hash(path.resolve(repo,file.path)),file.sha256)};
const save=(file,obj)=>writeFileSync(file,JSON.stringify(obj,null,2)+'\n',{flag:'wx'});
const copy=(src,dst)=>copyFileSync(src,dst,constants.COPYFILE_EXCL);
verify();
mkdirSync(data);
const start=path.join(study,'from-128.bin');
copy(session,start);
assert.equal(hash(start),'6362831E113966B6B63A036B4219ED0DCFA89C0350988485504CC5C9AB87D8CC');
const out=path.join(study,'training');
const files=[start,parent,gait,motor,starts,trainer,path.join(archive,'protocol.md'),selected];
save(path.join(data,'bindings.json'),files.map(f=>({file:path.relative(repo,f),sha256:hash(f)})));
const args=['fork',gait,motor,starts,out,'1','360','0',start,read(path.join(evidence,'data/training/result.json')).task,'35'];
const begin=performance.now();
try {
    const {stdout,stderr}=await execute(trainer,args,{cwd:repo,windowsHide:true,timeout:385000});
    save(path.join(data,'execution.json'),{code:0,stdout,stderr,wall_s:(performance.now()-begin)/1000});
} catch(e) {
    save(path.join(data,'execution.json'),{code:e.code,signal:e.signal,stdout:e.stdout,stderr:e.stderr,wall_s:(performance.now()-begin)/1000});
    throw e;
} finally {verify()}
for(const name of ['parent-import.json','input-expansion.json','distant-senses.json','maneuver-inputs.json',
                    'time-limit-bootstrap-check.json','result.json','arms.csv','on-policy.csv','actor-0.bin'])
    copy(path.join(out,name),path.join(data,name));
for(const arm of ['short','long','entropy']) {
    mkdirSync(path.join(data,arm));
    for(const name of ['actor.bin','session.bin'])copy(path.join(out,arm,name),path.join(data,arm,name));
}
assert.equal(read(path.join(data,'parent-import.json')).parent_update,128);
assert.equal(read(path.join(data,'result.json')).samples,24576);

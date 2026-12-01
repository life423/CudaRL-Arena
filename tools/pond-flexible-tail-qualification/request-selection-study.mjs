import assert from 'node:assert/strict';
import {execFile} from 'node:child_process';
import {promisify} from 'node:util';
import {copyFileSync,constants,mkdirSync,readFileSync,writeFileSync} from 'node:fs';
import path from 'node:path';
import {repo,gait,motor,hash} from './shore-boundary-run.mjs';
import {csv} from './publication.mjs';
import {screenRequests} from './request-selection-screen.mjs';

const run=promisify(execFile);
const evidence=path.join(repo,'assets/research-evidence');
const archive=path.join(evidence,'pond-flexible-tail-request-selection-v1');
const data=path.join(archive,'data');
const credit=path.join(evidence,'pond-flexible-tail-credit-window-v1/data');
const parent=path.join(credit,'long/actor.bin'), session=path.join(credit,'long/session.bin');
const native=path.join(repo,'build/flexible-tail/request-selection-v1/native/Release');
const trainer=path.join(native,'pond_flexible_tail_rate_chooser.exe'),forks=path.join(native,'shore_free_choices.exe');
// Same fixed-request observer, elapsed-time and movement gates used for the reference.
const evaluator=path.join(repo,'build/flexible-tail/credit-window-v1/native/Release/pond_flexible_tail_rate_evaluate.exe');
const starts=path.join(evidence,'pond-flexible-tail-reliable-chooser-v1/data/inputs/train-worlds.bin');
const training=path.join(data,'training');
const save=(file,x)=>writeFileSync(file,JSON.stringify(x,null,2)+'\n',{flag:'wx'});
const read=f=>JSON.parse(readFileSync(f,'utf8'));
const protectedInputs=read(path.join(evidence,'pond-flexible-tail-request-duration-v1/comparison/bindings.json'))
    .filter(x=>!x.file.endsWith('.exe'));
const verify=()=>{for(const f of protectedInputs)assert.equal(hash(path.resolve(repo,f.file)),f.sha256);};
const bind=files=>files.map(f=>({file:path.relative(repo,f),sha256:hash(f)}));

async function execute(exe,args,note,timeout){
    const begin=performance.now();
    try{
        const result=await run(exe,args,{cwd:repo,windowsHide:true,timeout});
        save(note,{exe,args,...result,code:0,wall_s:(performance.now()-begin)/1000});
    }catch(e){
        save(note,{exe,args,stderr:e.stderr,stdout:e.stdout,code:e.code,signal:e.signal,wall_s:(performance.now()-begin)/1000});throw e;
    }finally{verify();}
}
const screen=(name,actor)=>screenRequests(name,actor,data,credit,evaluator);
verify();
mkdirSync(data);
const start=path.join(data,'parent-session.bin');copyFileSync(session,start,constants.COPYFILE_EXCL);
const task=csv(path.join(credit,'arms.csv')).find(r=>r.arm==='long').task;
assert.equal(hash(start),hash(session));assert.equal(hash(parent),'36196D74BF458D5D3275139DA6D8D61EB0F3B20E5CCC77041FF90B52B673D909');
save(path.join(data,'bindings.json'),[...protectedInputs,...bind([trainer,evaluator,forks,starts,session,start,parent,path.join(archive,'protocol.md')])]);
const scores=[];let initial;
for(let update=1;update<=3;++update){
    const args=[update===1?'fork':'resume',gait,motor,starts,training,'3','1080','0'];
    if(update===1)args.push(start,task,'65');
    console.log('Starting request-selection GPU PPO update '+update);
    await execute(trainer,args,path.join(data,'update-'+update+'.receipt.json'),390000);
    const result=read(path.join(training,'result.json'));
    assert.equal(result.updates_completed,update);assert.equal(result.executed_samples,24576);
    assert(result.executed_actor_steps>0 && result.executed_actor_steps===result.executed_critic_steps);
    save(path.join(data,'update-'+update+'.json'),result);
    if(update===1)initial=await screen('initial',path.join(training,'actor-0.bin'));
    const score=await screen('update-'+update,path.join(training,'actor-'+update+'.bin'));
    scores.push(score);
    if(score.eligible||!score.retained)break;
}
const last=scores.length, selected=scores.at(-1).eligible?last:null;
save(path.join(data,'selection.json'),{selected,last,initial,scores});
const fixtures=[72,75,80].flatMap(mm=>['ccw','cw'].map(sign=>path.join(evidence,
    'pond-flexible-tail-shore-practice-v1/release-diagnostic',String(mm),'parallel_'+sign+'-fork.bin')));
const dir=path.join(data,'held-out');mkdirSync(dir);
save(path.join(dir,'bindings.json'),bind([path.join(data,'selection.json'),...fixtures,forks,gait,motor]));
for(const [label,actor] of [['parent',parent],['initial',path.join(training,'actor-0.bin')],['candidate',path.join(training,'actor-'+last+'.bin')]]){
    const dest=path.join(dir,label+'.csv');
    await execute(forks,[gait,motor,actor,dest,...fixtures],dest+'.receipt.json',65000);
    assert.equal(csv(dest).length,102);
}
verify();console.log(JSON.stringify({selected,last,scores}));

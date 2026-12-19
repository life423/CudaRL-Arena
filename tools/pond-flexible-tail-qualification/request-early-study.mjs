import assert from 'node:assert/strict';
import {spawn} from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import {createInterface} from 'node:readline';
import {performance} from 'node:perf_hooks';
import {repo,gait,motor,hash} from './shore-boundary-run.mjs';
import {csv} from './publication.mjs';
import {screenRequests} from './request-selection-screen.mjs';

const source=path.join(repo,'assets/research-evidence');
const archive=path.join(source,'pond-flexible-tail-request-early-v1'),data=path.join(archive,'data');
const original=path.join(source,'pond-flexible-tail-request-selection-v1/data');
const diagnostic=path.join(source,'pond-flexible-tail-request-diagnostic-v1');
const credit=path.join(source,'pond-flexible-tail-credit-window-v1/data');
const build=path.join(repo,'build/flexible-tail/request-early-v1');
const exe=path.join(build,'native/Release/request_early_checkpoints.exe');
const evaluator=path.join(repo,'build/flexible-tail/credit-window-v1/native/Release/pond_flexible_tail_rate_evaluate.exe');
const starts=path.join(source,'pond-flexible-tail-reliable-chooser-v1/data/inputs/train-worlds.bin');
const raw=path.join(diagnostic,'replay/reconstructed.csv'),train=path.join(data,'training');
const read=f=>JSON.parse(fs.readFileSync(f,'utf8'));
const save=(f,v)=>fs.writeFileSync(f,JSON.stringify(v,null,2)+'\n',{flag:'wx'});
const verify=bindings=>{for(const b of bindings)assert.equal(hash(path.resolve(repo,b.file)),b.sha256,b.file);};
function bind(files){return files.map(f=>({file:path.relative(repo,f),sha256:hash(f)}));}
const protectedInputs=read(path.join(diagnostic,'replay.receipt.json')).bound;
verify(protectedInputs);fs.mkdirSync(data);
const copy=path.join(data,'pre-update-session.bin');
fs.copyFileSync(path.join(original,'training/checkpoints/session-0.bin'),copy,fs.constants.COPYFILE_EXCL);
const reference=path.join(data,'reference.bin'),prior=csv(raw);
assert.equal(prior.length,24576);
const buf=Buffer.alloc(prior.length*16);
for(const [i,r] of prior.entries()){
    assert.equal(1024*Number(r.slot)+Number(r.lane),i);
    buf.writeInt32LE(Number(r.action),16*i);
    for(const [j,k] of ['reward','p_old','raw'].entries())buf.writeFloatLE(Number(r[k]),16*i+4*(j+1));
}
fs.writeFileSync(reference,buf,{flag:'wx'});
const inputs=[...protectedInputs,...bind([copy,reference,raw,exe,evaluator,path.join(archive,'protocol.md'),
    path.join(repo,'tools/pond-flexible-tail-qualification/request-selection-screen.mjs')])];
save(path.join(data,'bindings.json'),inputs);
const task=read(path.join(original,'training/result.json')).task;
const args=[gait,motor,starts,copy,reference,train,task],began=performance.now();
const child=spawn(exe,args,{cwd:repo,windowsHide:true,stdio:['pipe','pipe','pipe']});
const closed=new Promise((resolve,reject)=>{child.once('error',reject);child.once('close',(code,signal)=>resolve({code,signal}));});
const lines=createInterface({input:child.stdout}),scores=[];
let stderr='',collectionTimer,collectionStart,collectionSeconds,lastRetained=0,selected=null,closedStep=null;
child.stderr.on('data',d=>{stderr+=d.toString();});
let timedOut=false;
const kill=()=>{timedOut=true;child.kill();};
const timer=setTimeout(kill,1200000);
try{
    for await(const line of lines){
        if(line.startsWith('CLOSED ')){
            const [,actorSteps,criticSteps]=line.split(' ');
            assert.equal(Number(actorSteps),scores.length-1);assert.equal(actorSteps,criticSteps);closedStep=Number(actorSteps);continue;
        }
        assert.match(line,/^SCREEN \d+$/);
        const step=Number(line.slice(7));assert.equal(step,scores.length);
        if(step===1){clearTimeout(collectionTimer);collectionSeconds=(performance.now()-collectionStart)/1000;}
        const name=step?'step-'+step:'initial',actor=path.join(train,'actor-'+step+'.bin');
        if(!step)assert.equal(hash(actor),hash(path.join(original,'training/actor-0.bin')));
        const started=performance.now();
        const score=await screenRequests(name,actor,data,credit,evaluator);
        verify(inputs);
        if(step===96)assert.equal(hash(actor),hash(path.join(original,'training/actor-1.bin')));
        if(score.retained)lastRetained=step;
        if(step&&score.eligible)selected=step;
        const stop=!score.retained||selected!==null||step===96;
        scores.push({step,...score,screen_s:(performance.now()-started)/1000,command:stop?'stop':'continue'});
        save(path.join(data,name+'-decision.json'),scores.at(-1));
        console.log(JSON.stringify({step,interior:score.interior,approach:score.approach,tangent:score.tangent,sustained:score.sustained,stop}));
        child.stdin.write((stop?'stop ':'continue ')+step+'\n');
        if(step===0&&!stop){collectionStart=performance.now();collectionTimer=setTimeout(kill,390000);}
    }
    const status=await closed;assert.equal(status.code,0,stderr);assert(!timedOut);
    assert.equal(closedStep,scores.length-1);assert(closedStep>0);verify(inputs);
    const checkpoints=Array.from({length:closedStep},(_,i)=>i+1).flatMap(n=>
        [path.join(train,'actor-'+n+'.bin'),path.join(train,'optimizer-'+n+'.bin')]);
    save(path.join(data,'checkpoint-hashes.json'),bind([...checkpoints,...['actor-0.bin','rollout.bin','post-collection.bin','optimizer.csv'].map(f=>path.join(train,f))]));
    save(path.join(data,'selection.json'),{selected,last_retained:lastRetained,executed_minibatches:closedStep,maximum:96,collection_and_first_step_s:collectionSeconds,
        total_wall_s:(performance.now()-began)/1000,scores,previous_endpoint:read(path.join(original,'screen/update-1/score.json'))});
}catch(e){
    child.kill();await closed;save(path.join(data,'failure.json'),{error:e.message,stderr,timedOut,scores});throw e;
}finally{clearTimeout(timer);clearTimeout(collectionTimer);}

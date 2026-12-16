import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import {spawn, execFileSync} from 'node:child_process';
import {createInterface} from 'node:readline';
import {fileURLToPath} from 'node:url';
import {repo,hash,evaluate} from './shore-boundary-run.mjs';
import {csv,stallPass} from './publication.mjs';
import {screenRequests} from './request-selection-screen.mjs';
import {compareFrozen,readCheckpoint} from './paired-frozen.mjs';

const root=path.join(repo,'assets/research-evidence');
const study=path.join(root,'pond-flexible-tail-split-chooser-v1');
const reference=path.join(root,'pond-flexible-tail-sequence-ppo-v1/data');
const credit=path.join(root,'pond-flexible-tail-credit-window-v1/data');
const read=file=>JSON.parse(fs.readFileSync(file,'utf8'));
const save=(file,data)=>fs.writeFileSync(file,JSON.stringify(data,null,2)+'\n',{flag:'wx'});
const profile=read(path.join(root,'pond-flexible-tail-collector-profile-v1/runs.json'));
const initial=read(path.join(reference,'step-0.json'));
const manifest=read(path.join(repo,'flexible-tail-preview/live_data/exploration-deployment.json'));
const bin=name=>path.join(repo,'build/flexible-tail/split-chooser-v1/native/Release',name+'.exe');
const trainer=bin('split_chooser_train'),greedy=bin('split_chooser_eval'),sampled=bin('split_chooser_sampled');
const inputFiles=profile.inputs.map(i=>path.resolve(repo,i.file));
const pins=[...profile.inputs,...manifest.files.map(({path:file,sha256})=>({file,sha256}))];
const source=path.join(repo,'tools/pond-flexible-tail-chooser');
for(const file of [trainer,greedy,sampled,bin('split_policy_test'),fileURLToPath(import.meta.url),
    path.join(study,'protocol.md'),path.join(reference,'step-0.json'),
    ...['request-split.cu','split-chooser.h','request-early-checkpoints.cu','train.cu','rate-evaluate.cpp',
        'CMakeLists.txt','clearance-prefetch.cuh','split-policy-test.cpp'].map(f=>path.join(source,f))]){
    pins.push({file:path.relative(repo,file),sha256:hash(file)});
}
function verify(){
    for(const pin of pins)assert.equal(hash(path.resolve(repo,pin.file)),pin.sha256,pin.file);
    assert.equal(manifest.motor_update,88);
    assert.equal(manifest.chooser_update,16);
    assert.equal(manifest.files.length,11);
}
function sameFile(a,b){assert.equal(hash(a),hash(b),a);}
async function screen(dir,kind,step){
    const actor=path.join(dir,'training','actor-'+step+'.bin'),name='step-'+step;
    const fixed=await screenRequests(name,actor,dir,credit,greedy);
    for(const suite of ['approach','tangent'])for(const depth of ['72','75','80']){
        const rel=path.join('screen',name,suite,depth);
        const old=path.join(reference,'screen','step-0',suite,depth);
        if(!step)sameFile(path.join(dir,rel,'cases.csv'),path.join(old,'cases.csv'));
        if(suite==='approach')sameFile(path.join(dir,rel,'initial-physical-states.bin'),path.join(old,'initial-physical-states.bin'));
    }
    const rows=[];
    for(const seed of [0x74bd1121,0x74bd1122]){
        const batch=await Promise.all([72,75,80].map(async depth=>{
            const key=path.join(String(seed),String(depth));
            const dest=path.join(dir,'sampled',name,key);
            await evaluate(actor,depth,dest,'--sampled-cool',seed,75,sampled);
            const old=path.join(reference,'sampled','step-0',key);
            sameFile(path.join(dest,'starts.csv'),path.join(old,'starts.csv'));
            if(!step && kind==='joint')sameFile(path.join(dest,'cases.csv'),path.join(old,'cases.csv'));
            const cases=csv(path.join(dest,'cases.csv'));
            assert.equal(cases.length,8);
            return cases;
        }));
        rows.push(...batch.flat());
    }
    const good=r=>r.fault==='0' && r.pass==='1' && +r.min_clearance_mm>0 && stallPass(r);
    const bank=rows.filter(r=>r.suite!=='interior' && good(r)).length;
    const inside=rows.filter(r=>r.suite==='interior' && good(r)).length;
    const losses=fixed.failures.filter(f=>!initial.fixed.failures.some(g=>
        g.suite===f.suite && g.case===f.case && g.depth_mm===f.depth_mm && g.fault===f.fault));
    const retained=fixed.retained && !losses.length && bank>=initial.sampled_bank && inside>=initial.sampled_interior;
    return {step,fixed,sampled_bank:bank,sampled_interior:inside,losses,retained,
        eligible:retained && fixed.eligible && bank>initial.sampled_bank};
}

async function arm(kind){
    verify();
    const dir=path.join(study,kind),training=path.join(dir,'training');
    fs.mkdirSync(dir);
    const args=[...inputFiles,training,profile.task,kind];
    save(path.join(dir,'bindings.json'),{pins,args,watchdog_s:900});
    const begin=performance.now();
    const child=spawn(trainer,args,{cwd:repo,windowsHide:true,stdio:['pipe','pipe','pipe']});
    const lines=createInterface({input:child.stdout})[Symbol.asyncIterator]();
    child.stderr.pipe(fs.createWriteStream(path.join(dir,'stderr.txt'),{flags:'wx'}));
    const closed=new Promise((resolve,reject)=>{child.once('close',resolve);child.once('error',reject);});
    const timer=setTimeout(()=>child.kill(),900000);
    const scores=[];
    let before=begin;
    try{
        for(const step of [0,-1,1,2,3,4]){
            const line=await lines.next();
            assert.equal(line.value,'SCREEN '+step,'Unexpected native stage '+line.value+' for '+kind);
            const now=performance.now();
            verify();
            if(step===-1){
                const [roll]=csv(path.join(training,'rollout.csv'));
                assert.equal(roll.worlds,'1024');assert.equal(roll.decisions,'24576');
                if(kind==='joint'){
                    for(const file of ['post-collection.bin','pairs.csv','collection.csv'])
                        sameFile(path.join(training,file),path.join(reference,'training',file));
                }
                save(path.join(dir,'collection.json'),{wall_s:(now-before)/1000,...roll});
                console.log(kind,'on-policy rollout verified',roll.decisions);
                child.stdin.write('continue -1\n');before=performance.now();
                continue;
            }
            const score=await screen(dir,kind,step);
            verify();
            score.trainer_wall_s=(now-before)/1000;
            score.assessment_wall_s=(performance.now()-now)/1000;
            save(path.join(dir,'step-'+step+'.json'),score);
            const checkpoint=readCheckpoint(dir,step);
            if(step)compareFrozen(readCheckpoint(dir,0),checkpoint);
            scores.push(score);
            const stop=step>0 && (!score.retained || score.eligible || step===4);
            console.log(kind,step,JSON.stringify({fixed:score.fixed.approach,sampled:score.sampled_bank,
                interior:score.fixed.interior,sampled_interior:score.sampled_interior,sustained:score.fixed.sustained,
                seconds:score.fixed.best_near_s,losses:score.losses,stop}));
            before=performance.now();
            child.stdin.write((stop?'stop ':'continue ')+step+'\n');
            if(stop)break;
        }
        const count=scores.length-1;
        assert((await lines.next()).value?.startsWith('CLOSED '+count+' '+count+' '));
        assert.equal(await closed,0);
        verify();
        const history=csv(path.join(training,'optimizer.csv'));
        assert.equal(history.length,count);
        for(const [i,h] of history.entries()){
            assert.equal(+h.actor_adam_steps,i+1);
            assert(+h.exact_kl<=.05 && +h.speed_or_joint_l2>0);
            assert(kind==='split'?+h.turn_l2>0:+h.turn_l2===0);
        }
        const result={kind,scores,history,elapsed_s:(performance.now()-begin)/1000,
            files:fs.readdirSync(training).map(file=>({file,sha256:hash(path.join(training,file))}))};
        save(path.join(dir,'result.json'),result);
        return result;
    }catch(error){
        child.kill();
        save(path.join(dir,'failure.json'),{message:error.message,scores});
        throw error;
    }finally{clearTimeout(timer);}
}
verify();
for(const name of ['joint','split'])assert(!fs.existsSync(path.join(study,name)),'Study already started');
console.log(execFileSync(bin('split_policy_test'),[],{windowsHide:true,timeout:20000,encoding:'utf8'}));
const joint=await arm('joint');
const split=await arm('split');
const comparisons=[];
for(let step=0;step<Math.min(joint.scores.length,split.scores.length);++step){
    comparisons.push({step,paired:compareFrozen(readCheckpoint(path.join(study,'joint'),step),
        readCheckpoint(path.join(study,'split'),step))});
}
save(path.join(study,'comparison.json'),{order:['joint','split'],comparisons});

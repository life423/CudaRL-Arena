import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import {spawn} from 'node:child_process';
import {createInterface} from 'node:readline';
import {repo,hash,gait,motor,evaluate} from './shore-boundary-run.mjs';
import {csv,stallPass} from './publication.mjs';
import {screenRequests} from './request-selection-screen.mjs';
const research=path.join(repo,'assets/research-evidence');
const archive=path.join(research,'pond-flexible-tail-temperature-v1'),data=path.join(archive,'data');
const early=path.join(research,'pond-flexible-tail-request-early-v1/data');
const credit=path.join(research,'pond-flexible-tail-credit-window-v1/data');
const native=path.join(repo,'build/flexible-tail/temperature-v1/native/Release');
const trainer=path.join(native,'request_early_checkpoints.exe'),sampled=path.join(native,'request_sampled_temperature.exe');
const evaluator=path.join(repo,'build/flexible-tail/credit-window-v1/native/Release/pond_flexible_tail_rate_evaluate.exe');
const starts=path.join(research,'pond-flexible-tail-reliable-chooser-v1/data/inputs/train-worlds.bin');
const task=JSON.parse(fs.readFileSync(path.join(research,'pond-flexible-tail-request-selection-v1/data/training/result.json'))).task;
const read=f=>JSON.parse(fs.readFileSync(f)),save=(f,v)=>fs.writeFileSync(f,JSON.stringify(v,null,2)+'\n',{flag:'wx'});
const bounds=[...read(path.join(early,'bindings.json')),...read(path.join(early,'checkpoint-hashes.json'))];
const verify=()=>{for(const b of bounds)assert.equal(hash(path.resolve(repo,b.file)),b.sha256,b.file);};
verify();fs.mkdirSync(data);
save(path.join(data,'bound.json'),[...bounds,...[trainer,sampled,evaluator,starts,path.join(archive,'protocol.md')].map(file=>({file:path.relative(repo,file),sha256:hash(file)}))]);
const arms=[],began=performance.now();
async function check(arm,step){
    const name='step-'+step,actor=path.join(arm.training,'actor-'+step+'.bin');
    if(!step)assert.equal(hash(actor),hash(path.join(early,'training/actor-1.bin')));
    const fixed=await screenRequests(name,actor,arm.dir,credit,evaluator);
    const all=[];
    for(const seed of [0x74bd1121,0x74bd1122]){
        const groups=await Promise.all([72,75,80].map(async depth=>{
            const dest=path.join(arm.dir,'sampled',name,String(seed),String(depth));
            await evaluate(actor,depth,dest,arm.temp===1?'--sampled-warm':'--sampled-cool',seed,75,sampled);
            const rows=csv(path.join(dest,'cases.csv'));
            assert.equal(rows.length,8);
            return {starts:hash(path.join(dest,'starts.csv')),rows};
        }));
        all.push(...groups);
    }
    const rows=all.flatMap(g=>g.rows);
    const safe=r=>r.fault==='0'&&r.pass==='1'&&Number(r.min_clearance_mm)>0&&stallPass(r);
    const outcome={step,temp:arm.temp,fixed,sampled_bank:rows.filter(r=>r.suite!=='interior'&&safe(r)).length,
        sampled_interior:rows.filter(r=>r.suite==='interior'&&safe(r)).length,stops:rows.filter(r=>r.fault!=='0').length,
        starts:all.map(g=>g.starts),wall_s:(performance.now()-began)/1000};
    arm.results.push(outcome);save(path.join(arm.dir,name+'.json'),outcome);
    return outcome;
}
function start(temp){
    const dir=path.join(data,String(temp));fs.mkdirSync(dir);
    const copy=file=>{const dst=path.join(dir,file);fs.copyFileSync(path.join(early,'training',file),dst,fs.constants.COPYFILE_EXCL);return dst;};
    const world=copy('post-collection.bin'),partial=copy('optimizer-1.bin'),training=path.join(dir,'training');
    const child=spawn(trainer,[gait,motor,starts,world,partial,training,task,String(temp)],{cwd:repo,windowsHide:true,stdio:['pipe','pipe','pipe']});
    const lines=createInterface({input:child.stdout})[Symbol.asyncIterator]();
    const timer=setTimeout(()=>child.kill(),900000);
    child.stderr.pipe(fs.createWriteStream(path.join(dir,'stderr.txt'),{flags:'wx'}));
    const closed=new Promise(resolve=>child.once('close',(code,signal)=>{clearTimeout(timer);resolve({code,signal});}));
    return {temp,dir,training,child,lines,closed,results:[]};
}
let chosen=null;
try{
    arms.push(start(1),start(.5));
    for(let step=0;step<=2;++step){
        await Promise.all(arms.map(async a=>{const msg=await a.lines.next();assert.equal(msg.value,'SCREEN '+step,fs.readFileSync(path.join(a.dir,'stderr.txt'),'utf8'));}));
        const scores=[];
        for(const a of arms)scores.push(await check(a,step));
        assert.deepEqual(scores[0].starts,scores[1].starts);verify();
        const candidates=scores.filter((s,i)=>step&&s.fixed.eligible&&s.sampled_bank>arms[i].results[0].sampled_bank&&s.sampled_interior>=arms[i].results[0].sampled_interior);
        chosen=candidates.sort((a,b)=>b.sampled_bank-a.sampled_bank||b.sampled_interior-a.sampled_interior||b.temp-a.temp)[0]??null;
        const stop=!!chosen||scores.some(s=>!s.fixed.retained)||step===2;
        console.log(JSON.stringify(scores.map(s=>[step,s.temp,s.sampled_bank,s.sampled_interior,s.fixed.approach,s.fixed.interior,stop])));
        for(const a of arms)a.child.stdin.write((stop?'stop ':'continue ')+step+'\n');
        if(stop)break;
    }
    for(const a of arms){
        const end=await a.lines.next();assert(end.value?.startsWith('CLOSED '+(a.results.length-1)+' '+(a.results.length-1)+' '));
        assert.equal((await a.closed).code,0);
    }
    verify();save(path.join(data,'result.json'),{chosen,arms:arms.map(a=>({temp:a.temp,scores:a.results,collection:csv(path.join(a.training,'collection.csv'))})),wall_s:(performance.now()-began)/1000});
}catch(e){
    for(const a of arms)a.child.kill();save(path.join(data,'failure.json'),{error:e.message});throw e;
}

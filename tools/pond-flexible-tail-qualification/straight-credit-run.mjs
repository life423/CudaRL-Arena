import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import {spawn,execFileSync} from 'node:child_process';
import {createInterface} from 'node:readline';
import {fileURLToPath} from 'node:url';
import {repo,hash,evaluate} from './shore-boundary-run.mjs';
import {csv,stallPass} from './publication.mjs';
import {screenRequests} from './request-selection-screen.mjs';
import {readCheckpoint,compareFrozen} from './paired-frozen.mjs';

const root=path.join(repo,'assets/research-evidence');
const parent=path.join(root,'pond-flexible-tail-split-chooser-v1/split');
const overlap=process.argv[2]==='--overlap';
const persistent=overlap||process.argv[2]==='--long-memory';
assert.equal(process.argv.length,persistent?3:2);
const historyCount=overlap?0:persistent?7:0,priorBatches=overlap?13:persistent?6:2;
const previous=path.join(root,overlap?'pond-flexible-tail-long-memory-v1/data':'pond-flexible-tail-straight-credit-v1/data');
const study=path.join(root,overlap?'pond-flexible-tail-overlap-v1':persistent?'pond-flexible-tail-long-memory-v1':'pond-flexible-tail-straight-credit-v1');
const data=path.join(study,'data'),training=path.join(data,'training');
const credit=path.join(root,'pond-flexible-tail-credit-window-v1/data');
const tools=path.dirname(fileURLToPath(import.meta.url));
const read=f=>JSON.parse(fs.readFileSync(f,'utf8'));
const save=(f,o)=>fs.writeFileSync(f,JSON.stringify(o,null,2)+'\n',{flag:'wx'});
const cpu=(file,args=[])=>JSON.parse(execFileSync(process.execPath,[path.join(tools,file),...args],{timeout:20000,windowsHide:true,encoding:'utf8'}));
const bin=name=>path.join(repo,'build/flexible-tail/straight-credit-v1/native/Release',name+'.exe');
const trainer=persistent?path.join(repo,'build/flexible-tail',overlap?'overlap-v1':'long-memory-v1','native/Release/split_chooser_train.exe'):bin('split_chooser_train');
const greedy=bin('split_chooser_eval'),sampled=bin('split_chooser_sampled');
const original=readCheckpoint(parent,2);
assert.equal(original.actor,'E928F695ED69E48EE1F1C0FF57F5A12551F3A70F59E61E158DB503125052B0A0');
const profile=read(path.join(root,'pond-flexible-tail-collector-profile-v1/runs.json'));
const manifest=read(path.join(repo,'flexible-tail-preview/live_data/exploration-deployment.json'));
const seedFiles=['post-collection.bin','optimizer-2.bin','actor-2.bin'];
const pins=[...profile.inputs.slice(0,3),...manifest.files.map(({path:file,sha256})=>({file,sha256}))];
for(const name of seedFiles){
    const source=path.join(parent,'training',name);
    const {sha256}=read(path.join(parent,'result.json')).files.find(f=>f.file===name);
    pins.push({file:path.relative(repo,source),sha256});
}
for(const f of [trainer,greedy,sampled,bin('split_policy_test'),fileURLToPath(import.meta.url),path.join(study,'protocol.md'),
    ...['straight-signal.mjs','straight-prior-audit.mjs','request-selection-screen.mjs','paired-frozen.mjs'].map(n=>path.join(tools,n)),
    ...[...(overlap?['overlap-credit.cuh']:[]),'request-split.cu','straight-credit.cuh','split-chooser.h','request-early-checkpoints.cu','train.cu','rate-evaluate.cpp',
        'rate_session.cuh','CMakeLists.txt','clearance-prefetch.cuh'].map(n=>path.join(tools,'../pond-flexible-tail-chooser',n))]){
    pins.push({file:path.relative(repo,f),sha256:hash(f)});
}
function verify(){
    for(const p of pins)assert.equal(hash(path.resolve(repo,p.file)),p.sha256,p.file);
    assert.equal(manifest.motor_update,88);assert.equal(manifest.chooser_update,16);
    assert.equal(manifest.files.length,11);
}
function same(a,b){assert.equal(hash(a),hash(b),a);}
function checkRow(file){
    const old=fs.readFileSync(path.join(parent,'training/actor-2.bin'));
    const cur=fs.readFileSync(file);
    assert.equal(old.length,cur.length);
    const start=old.length-264*4;
    assert.deepEqual(old.subarray(24,start),cur.subarray(24,start));
    const active=i=>i>=160&&i<192||i===261;
    let changed=0;
    for(let i=0;i<264;i++){
        const x=cur.readFloatLE(start+i*4);assert(Number.isFinite(x));
        if(x!==old.readFloatLE(start+i*4)){assert(active(i));changed++;}
    }
    return changed;
}
async function screen(k){
    const name='step-'+k,actor=path.join(training,'actor-'+k+'.bin'),changed=checkRow(actor);
    if(!k)assert.equal(hash(actor),original.actor);
    const fixed=await screenRequests(name,actor,data,credit,greedy);
    const key=(suite,mm)=>path.join('screen',name,suite,String(mm));
    const ref=(suite,mm)=>path.join(parent,'screen','step-2',suite,String(mm));
    let straight=0,decisions=0;
    for(const mm of [72,75,80]){
        for(const suite of ['approach','tangent']){
            const d=path.join(data,key(suite,mm)),base=ref(suite,mm);
            if(!k)same(path.join(d,'cases.csv'),path.join(base,'cases.csv'));
            if(suite==='approach'){
                same(path.join(d,'initial-physical-states.bin'),path.join(base,'initial-physical-states.bin'));
                for(const c of csv(path.join(d,'cases.csv'))){
                    for(const r of csv(path.join(d,'traces',c.case+'.csv')))if(r.event==='decision'){
                        decisions++;straight+=+r.action%5===2;
                    }
                }
            }
        }
    }
    const all=[];
    for(const seed of [0x74bd1121,0x74bd1122]){
        const batch=await Promise.all([72,75,80].map(async mm=>{
            const sub=path.join(String(seed),String(mm));
            const d=path.join(data,'sampled',name,sub),base=path.join(parent,'sampled','step-2',sub);
            await evaluate(actor,mm,d,'--sampled-cool',seed,75,sampled);
            same(path.join(d,'starts.csv'),path.join(base,'starts.csv'));
            if(!k)same(path.join(d,'cases.csv'),path.join(base,'cases.csv'));
            return csv(path.join(d,'cases.csv'));
        }));
        all.push(...batch.flat());
    }
    const failures=all.filter(r=>r.fault!=='0'||r.pass!=='1'||+r.min_clearance_mm<=0||!stallPass(r));
    const sampled_interior=12-failures.filter(r=>r.suite==='interior').length;
    const sampled_bank=36-failures.filter(r=>r.suite!=='interior').length;
    const retained=fixed.retained&&fixed.failures.length===0&&sampled_bank>=35&&sampled_interior===12;
    const eligible=retained&&fixed.eligible&&sampled_bank===36;
    const score={step:k,changed,straight,decisions,fixed,sampled_bank,sampled_interior,failures,retained,eligible};
    save(path.join(data,name+'.json'),score);
    const cp=readCheckpoint(data,k);
    if(!k)assert.deepEqual(cp.cases,original.cases);
    else compareFrozen(readCheckpoint(data,0),cp);
    return score;
}
verify();
const audit=cpu('straight-prior-audit.mjs');
console.log(execFileSync(bin('split_policy_test'),[],{windowsHide:true,encoding:'utf8',timeout:20000}));
fs.mkdirSync(data);
save(path.join(data,'prior.json'),audit);
const copies=seedFiles.map(name=>{
    const f=path.join(data,name),src=path.join(parent,'training',name);
    fs.copyFileSync(src,f,fs.constants.COPYFILE_EXCL);same(f,src);
    pins.push({file:path.relative(repo,f),sha256:hash(f)});
    return f;
});
const args=[...pins.slice(0,3).map(p=>path.resolve(repo,p.file)),copies[0],copies[1],training,profile.task,'--straight-credit',copies[2]];
if(persistent){
    const rel=path.join(overlap?'history-7':'batch-4','worlds.bin'),source=path.join(previous,'training',rel);
    const {sha256}=read(path.join(previous,'result.json')).hashes.find(p=>p.file===rel);
    assert.equal(sha256,overlap?'A1CA66949AF0267D9D2B6969E9CBBF065065C67D04AE2BCC31C68E3F11097C4F':'CA768A9523E2E4AE08D079642038384F70C74165F9A4E481DE31634D02C4A6D7');
    assert.equal(hash(source),sha256);
    args[3]=path.join(data,'inherited-worlds.bin');
    fs.copyFileSync(source,args[3],fs.constants.COPYFILE_EXCL);
    for(const file of [source,args[3]])pins.push({file:path.relative(repo,file),sha256});
    args[7]=overlap?'--overlap':'--long-memory';args.push(copies[0]);
}
save(path.join(data,'bindings.json'),{pins,args,watchdog_s:900});
verify();
const start=performance.now(),scores=[],batches=[],history=[];
const child=spawn(trainer,args,{cwd:repo,windowsHide:true,stdio:['pipe','pipe','pipe']});
const lines=createInterface({input:child.stdout})[Symbol.asyncIterator]();
child.stderr.pipe(fs.createWriteStream(path.join(data,'stderr.txt'),{flags:'wx'}));
const closed=new Promise((resolve,reject)=>{child.once('close',resolve);child.once('error',reject);});
const timer=setTimeout(()=>child.kill(),900000);
let before=start;
try{
    const stages=[0];
    for(let h=1;h<=historyCount;h++)stages.push(-h);
    for(let b=1;b<=4;b++)stages.push(-historyCount-b,4*b-3,4*b-2,4*b-1,4*b);
    for(const k of stages){
        const line=await lines.next();const now=performance.now();
        assert.equal(line.value,'SCREEN '+k,'Native stage '+line.value+' expected '+k);
        verify();
        let stop=false;
        if(k<0){
            const burn=-k<=historyCount;
            const d=path.join(training,burn?'history-'+(-k):'batch-'+(-k-historyCount));
            const [r]=csv(path.join(d,'rollout.csv'));
            assert.deepEqual([+r.worlds,+r.decisions,+r.first_draw],[1024,24576,(priorBatches-1-k)*24]);
            const [a]=csv(path.join(d,'collection.csv'));
            assert(+a.max_logit_error<=.0001);
            const sample={wall_s:(now-before)/1000,...r,...a};
            if(persistent){
                const lanes=csv(path.join(d,'memory.csv'));
                assert.equal(lanes.length,1024);
                const sum=fn=>lanes.reduce((n,v)=>n+fn(v),0);
                assert.equal(sum(v=>+v.terminals),+a.endings);
                for(const [i,v] of lanes.entries()){
                    assert.equal(+v.lane,i);
                    if(v.before_generation===v.after_generation){
                        assert.equal(+v.after_decisions,+v.before_decisions+24);
                        assert(+v.after_visits>=+v.before_visits);
                    }
                }
                sample.over_2min=sum(v=>Number(!+v.after_ended&&+v.after_decisions>=150));
                sample.ahead=sum(v=>+v.ahead_either);
                sample.sector_ahead=sum(v=>+v.sector_ahead);
                sample.mean_cells=sum(v=>+v.after_visits)/1024;
                if(overlap){
                    if(k===-1){
                        for(const file of ['memory.csv','worlds.bin','collection.csv'])
                            same(path.join(d,file),path.join(previous,'training/batch-1',file));
                    }
                    const extra=path.join(d,'continuation');
                    const [suffix]=csv(path.join(extra,'rollout.csv')),[audit]=csv(path.join(extra,'collection.csv'));
                    assert.deepEqual([+suffix.worlds,+suffix.decisions,+suffix.first_draw],[1024,23552,0x40000000+Number(r.first_draw)]);
                    assert(+audit.rows===23552 && +audit.max_logit_error<=.0001);
                    const continued=csv(path.join(extra,'memory.csv'));
                    assert.equal(continued.length,1024);
                    for(const [i,v] of continued.entries()){
                        assert.equal(+v.lane,i);
                        for(const key of ['generation','ended','visits','decisions'])
                            assert.equal(v['before_'+key],lanes[i]['after_'+key]);
                    }
                    sample.continuation={...suffix,...audit};
                }
            }
            (burn?history:batches).push(sample);
            console.log(burn?'Verified history':'Verified PPO batch',-k,JSON.stringify(sample));
        }else{
            if(k){
                const row=csv(path.join(training,'optimizer.csv')).at(-1);
                assert.deepEqual([+row.step,+row.actor_age,+row.critic_age],[k,k+2,k+10070]);
                assert(+row.exact_kl<=.05&&+row.row_l2_change>0);
            }
            const result=await screen(k);
            scores.push({...result,trainer_s:(now-before)/1000,assessment_s:(performance.now()-now)/1000});
            stop=!result.retained||result.eligible||k===16;
            console.log('Screen',k,JSON.stringify({bank:result.fixed.approach,sampled_bank:result.sampled_bank,
                interior:result.fixed.interior,sampled_interior:result.sampled_interior,
                tangent:result.fixed.tangent,sustained:result.fixed.sustained,straight:result.straight,stop}));
        }
        verify();
        before=performance.now();child.stdin.write((stop?'stop ':'continue ')+k+'\n');
        if(stop)break;
    }
    const steps=scores.length-1;
    assert.equal((await lines.next()).value,'CLOSED '+steps+' '+steps+' '+(history.length+batches.length)*24576);
    assert.equal(await closed,0);
    const elapsed_s=(performance.now()-start)/1000;
    verify();
    const selected=scores.filter(r=>r.retained&&r.step).at(-1)?.step??null;
    const hashes=fs.readdirSync(training,{recursive:true}).filter(f=>fs.statSync(path.join(training,f)).isFile())
        .map(file=>({file,sha256:hash(path.join(training,file))}));
    save(path.join(data,'result.json'),{steps,history,batches,scores,elapsed_s,selected,hashes});
    for(let b=1;b<=batches.length;b++){
        const folder=path.join(training,'batch-'+b);
        save(path.join(data,'signal-'+b+'.json'),cpu('straight-signal.mjs',[path.join(folder,'signal.csv')]));
    }
    console.log('Complete',steps,selected,elapsed_s);
}catch(e){
    child.kill();save(path.join(data,'failed.json'),{error:e.message,scores,batches,history});throw e;
}finally{clearTimeout(timer);}

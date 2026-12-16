// Read-only decomposition of two archived whole-rollout updates. No training executable.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {repo,hash,evaluate} from './shore-boundary-run.mjs';
import {csv,stallPass} from './publication.mjs';

const root=path.join(repo,'assets/research-evidence');
const output=path.join(root,'pond-flexible-tail-parent-momentum-v1');
const study=n=>path.join(root,'pond-flexible-tail-'+n+'-v1/data');
const sequence=study('sequence-ppo');
const read=f=>JSON.parse(fs.readFileSync(f,'utf8'));
const save=(f,o)=>fs.writeFileSync(f,JSON.stringify(o,null,2)+'\n',{flag:'wx'});
const f=Math.fround;
const same=(a,b)=>assert.equal(hash(a),hash(b),a);
const weights=2607;
function checksum(bytes){
    let h=14695981039346656037n;
    for(const x of bytes)h=BigInt.asUintN(64,(h^BigInt(x))*1099511628211n);
    return h;
}
function payload(file){
    const b=fs.readFileSync(file);
    assert.equal(b.toString('ascii',0,8),'CDRLCKP1');
    assert.equal(b.readBigUInt64LE(8),BigInt(b.length-24));
    assert.equal(b.readBigUInt64LE(16),checksum(b.subarray(24)));
    return b;
}
function state(file,actor,step){
    const b=payload(file),template=payload(actor);
    assert.equal(b.readUInt32LE(24),1);
    assert.equal(b.readInt32LE(28),step);
    let i=44;
    function array(n){
        assert.equal(b.readBigUInt64LE(i),BigInt(n));i+=8;
        const a=Array.from({length:n},(_,j)=>b.readFloatLE(i+j*4));i+=4*n;
        assert(a.every(Number.isFinite));return a;
    }
    const w=array(weights);
    assert.deepEqual(template.subarray(64),b.subarray(44,i));
    array(2145); // critic, 65 -> 32 -> 1
    function adam(n){
        const [lr,b1,b2,eps,maxNorm]=Array.from({length:5},(_,j)=>b.readFloatLE(i+j*4));
        const age=b.readInt32LE(i+20);i+=24;
        const m=array(n),v=array(n);
        assert(v.every(x=>x>=0));
        return {age,m,v,lr,b1,b2,eps,maxNorm};
    }
    const a=adam(weights);adam(2145);
    assert.equal(i+16,b.length);
    const ages=[a.age,b.readInt32LE(i),b.readInt32LE(i+4)];
    return {...a,w,ages,template,settings:b.subarray(32,44).toString('hex')};
}
function write(file,template,w){
    const b=Buffer.from(template);
    assert.equal(w.length,weights);
    assert(w.every(Number.isFinite));
    w.forEach((x,j)=>b.writeFloatLE(x,72+j*4));
    b.writeBigUInt64LE(checksum(b.subarray(24)),16);
    fs.writeFileSync(file,b,{flag:'wx'});
    payload(file);
}

// Keep each recorded v, age (including both added column groups) and learning rate.
// Attribute only the part of m that predates the *entire* two-pass experiment.
export function decompose(states){
    const [parent]=states,results=[];
    let full=parent.w,without=parent.w,only=parent.w;
    for(const [index,after] of states.slice(1).entries()){
        const before=states[index],step=index+1;
        for(const key of ['lr','b1','b2','eps','maxNorm','settings'])assert.equal(parent[key],after[key]);
        assert.deepEqual(after.ages,parent.ages.map(x=>x+step));
        const update=(w,i,m)=>{
            const col=i<65*32?i%65:-1;
            const age=after.ages[col>=35?2:col>=32?1:0];
            const c1=f(1-after.b1**age),c2=f(1-after.b2**age);
            const denom=f(f(Math.sqrt(f(after.v[i]/c2)))+after.eps);
            return f(w-f(f(after.lr*f(m/c1))/denom));
        };
        const inherited=parent.m.map(m=>after.b1**step*m);
        const newInfo=after.m.map((m,i)=>m-inherited[i]);
        full=full.map((w,i)=>update(w,i,after.m[i]));
        without=without.map((w,i)=>update(w,i,newInfo[i]));
        only=only.map((w,i)=>update(w,i,inherited[i]));
        const maxError=Math.max(...full.map((x,i)=>Math.abs(x-after.w[i])));
        assert(maxError<1e-7);
        const norm=w=>Math.hypot(...w.map((x,i)=>x-parent.w[i]));
        const variants={full,without,only};
        if(step===2){
            // Same step-1 weights and same recorded second gradient. Compare the
            // old single-decision analysis with removing just the parent's carry.
            variants.lastWithoutParent=before.w.map((w,i)=>update(w,i,newInfo[i]));
            variants.lastWithoutAll=before.w.map((w,i)=>update(w,i,after.m[i]-after.b1*before.m[i]));
        }
        results.push({variants,stats:{step,maxError,ages:after.ages,fullL2:norm(full),
            withoutL2:norm(without),onlyL2:norm(only)}});
    }
    return results;
}

function prepare(arm){
    const data=study(arm),dir=path.join(output,arm);
    const result=read(path.join(data,'result.json'));
    const actor=k=>path.join(data,'training','actor-'+k+'.bin');
    const optimizer=k=>path.join(data,k?'training':'','optimizer-'+(k||1)+'.bin');
    same(optimizer(0),path.join(study('request-early'),'training/optimizer-1.bin'));
    for(const x of result.files)assert.equal(hash(path.join(data,'training',x.file)),x.sha256);
    const states=[0,1,2].map(k=>state(optimizer(k),actor(k),k||1));
    const calculations=decompose(states);
    const actors={parent:actor(0),actual1:actor(1),actual2:actor(2)};
    fs.mkdirSync(dir);
    for(const {variants,stats} of calculations)for(const [label,w] of Object.entries(variants)){
        const name=label+stats.step,file=path.join(dir,name+'.bin');
        write(file,states[0].template,w);
        actors[name]=file;
    }
    const digests=files=>Object.fromEntries(Object.entries(files).map(([n,p])=>[n,hash(p)]));
    const summary={arm,parentAges:states[0].ages,beta1:states[0].b1,optimizer:digests([0,1,2].map(optimizer)),
        actors:digests(actors),calculations:calculations.map(x=>x.stats)};
    save(path.join(dir,'arithmetic.json'),summary);
    return {dir,data,actors,summary};
}

const seed=1833833067;
const exe=name=>path.join(repo,'build/flexible-tail',name);
const trace=exe('request-diagnostic-v1/native/Release/request_development_trace.exe');
const safe=r=>r.fault==='0'&&r.pass==='1'&&stallPass(r)&&+r.min_clearance_mm>0;
async function firstChoice(group,label){
    const out=path.join(group.dir,label,'approach75');
    const archived=path.join(group.data,'screen/step-0/approach/75');
    const receipt=await evaluate(group.actors[label],75,out,'--maneuver-screen',seed,20,trace);
    assert.equal(receipt.inputs[0].hash,read(path.join(sequence,'held-out/approach-2.receipt.json')).inputs[0].hash);
    for(const file of ['starts.csv','initial-physical-states.bin'])same(path.join(out,file),path.join(archived,file));
    const rows=csv(path.join(out,'cases.csv'));
    assert.equal(rows.length,8);
    const r=rows.find(x=>x.case==='approach_ccw');
    const d=csv(path.join(out,'traces/approach_ccw.csv')).find(x=>x.event==='decision');
    assert.equal(+d.time_s,.8);
    assert.equal(+r.seed,seed);
    const logits=Array.from({length:15},(_,i)=>+d['logit'+i]);
    assert.equal(logits.indexOf(Math.max(...logits)),+d.action);
    const summary={action:+d.action,speed:+d.requested_speed_mm_s,rate:+d.requested_course_rate_deg_s,
        margin:logits[9]-logits[4],safe:safe(r),seconds:+r.simulated_s,fault:+r.fault,
        minBound_mm:+r.min_clearance_mm,stallControls:+r.max_stall_controls,cells:+r.unique_cells};
    if(label.startsWith('actual')||label==='parent'){
        const stage=label==='parent'?0:label.at(-1);
        same(path.join(out,'cases.csv'),path.join(group.data,'screen/step-'+stage+'/approach/75/cases.csv'));
    }
    return summary;
}

async function check75(group){
    const results={};
    const keys=Object.keys(group.actors);
    for(let i=0;i<keys.length;i+=3){
        const part=keys.slice(i,i+3);
        const rows=await Promise.all(part.map(k=>firstChoice(group,k)));
        part.forEach((k,j)=>{results[k]=rows[j];});
    }
    for(const step of [1,2]){
        const decisions=k=>csv(path.join(group.dir,k+step,'approach75/traces/approach_ccw.csv'))
            .filter(r=>r.event==='decision').map(r=>r.action);
        assert.deepEqual(decisions('full'),decisions('actual'));
        const {margin,...actual}=results['actual'+step],{margin:other,...full}=results['full'+step];
        assert(Math.abs(margin-other)<1e-6);
        assert.deepEqual(full,actual);
    }
    save(path.join(group.dir,'replay75.json'),results);
    console.table(Object.entries(results).map(([label,r])=>({label,margin:r.margin,speed:r.speed,seconds:r.seconds})));
}

async function run(){
    const live=read(path.join(repo,'flexible-tail-preview/live_data/exploration-deployment.json'));
    const verify=()=>{
        assert.equal(live.motor_update,88);
        for(const i of live.files)assert.equal(hash(path.join(repo,i.path)),i.sha256);
    };
    verify();fs.mkdirSync(output);
    const groups=['sequence-ppo','approach-credit'].map(prepare);
    for(const group of groups){
        console.log(group.summary.arm,group.summary.calculations);
        await check75(group);
        verify();
    }
}
if(process.argv[1]&&path.resolve(process.argv[1])===fileURLToPath(import.meta.url))await run();

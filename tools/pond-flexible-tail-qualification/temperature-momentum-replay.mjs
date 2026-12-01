import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import {repo,evaluate,hash} from './shore-boundary-run.mjs';
import {csv,stallPass} from './publication.mjs';

const parent=path.join(repo,'assets/research-evidence');
const study=path.join(parent,'pond-flexible-tail-temperature-v1/data');
const output=path.join(parent,'pond-flexible-tail-temperature-momentum-v1');
const exe=path.join(repo,'build/flexible-tail/request-diagnostic-v1/native/Release/request_development_trace.exe');
const seed=1833833067,name='approach_ccw',f=Math.fround;
const read=file=>JSON.parse(fs.readFileSync(file,'utf8'));
function checksum(buf){
    let h=14695981039346656037n;
    for(const b of buf)h=BigInt.asUintN(64,(h^BigInt(b))*1099511628211n);
    return h;
}
function payload(file){
    const b=fs.readFileSync(file);assert.equal(b.readBigUInt64LE(8),BigInt(b.length-24));
    assert.equal(b.readBigUInt64LE(16),checksum(b.subarray(24)));return b;
}
function optimizer(file){
    const b=payload(file);assert.equal(b.readUInt32LE(24),1);let i=44;
    function array(){const n=Number(b.readBigUInt64LE(i));i+=8;const a=Array.from({length:n},(_,j)=>b.readFloatLE(i+j*4));i+=4*n;return a;}
    const w=array();array();const [lr,b1,b2,eps]=Array.from({length:4},(_,j)=>b.readFloatLE(i+j*4));
    const age=b.readInt32LE(i+20);i+=24;const m=array(),v=array();
    return {w,lr,b1,b2,eps,age,m,v,age1:b.readInt32LE(b.length-16),age2:b.readInt32LE(b.length-12)};
}
function writeActor(file,template,expected,weights){
    const buf=payload(template),pos=buf.length-4*weights.length;
    assert.equal(buf.readBigUInt64LE(pos-8),BigInt(weights.length));
    weights.forEach((w,i)=>{assert.equal(buf.readFloatLE(pos+i*4),expected[i]);buf.writeFloatLE(w,pos+i*4);});
    buf.writeBigUInt64LE(checksum(buf.subarray(24)),16);fs.writeFileSync(file,buf,{flag:'wx'});
}
function replay(before,after){
    const full=[],without=[];let error=0,unequal=0,roundingBound=0;
    assert.equal(after.age,before.age+1);assert.equal(after.age1,before.age1+1);assert.equal(after.age2,before.age2+1);
    for(const k of ['lr','eps','b1','b2'])assert.equal(before[k],after[k]);
    for(let i=0;i<before.w.length;++i){
        const col=i<65*32?i%65:-1,age=col>=35?after.age2:col>=32?after.age1:after.age;
        const bc1=f(1-after.b1**age),bc2=f(1-after.b2**age);
        const divisor=f(f(Math.sqrt(f(after.v[i]/bc2)))+after.eps);
        const updated=m=>f(before.w[i]-f(f(after.lr*f(m/bc1))/divisor));
        // Adam records its post-clipping batch contribution in its first moment.
        // Remove only the carried first moment. Both branches use the saved
        // post-step second moment, including this exact minibatch's contribution.
        const old=after.b1*before.m[i],innovation=after.m[i]-old;
        full.push(updated(after.m[i]));without.push(updated(f(innovation)));
        error=Math.max(error,Math.abs(full[i]-after.w[i]));
        unequal+=full[i]!==after.w[i];
        roundingBound=Math.max(roundingBound,after.lr/bc1/divisor*(Math.abs(old)+Math.abs(after.m[i]))*2**-22);
    }
    assert(error<1e-7);
    return {full,without,error,unequal,roundingBound};
}
function distribution(row,T){
    const logits=Array.from({length:15},(_,j)=>+row['logit'+j]/T);
    const peak=Math.max(...logits),unnorm=logits.map(x=>Math.exp(x-peak)),sum=unnorm.reduce((x,y)=>x+y,0);
    const p=unnorm.map(x=>x/sum);
    return {joint:p,by_speed:[0,5,10].map(i=>p.slice(i,i+5).reduce((x,y)=>x+y,0)),greedy:logits.indexOf(peak)};
}
async function swim(dir,label,actor,override){
    const root=path.join(dir,label);fs.mkdirSync(root);
    if(override)fs.writeFileSync(path.join(root,'one-choice.txt'),[name,...override].join(' ')+'\n',{flag:'wx'});
    const dest=path.join(root,'assessment');
    await evaluate(actor,75,dest,'--maneuver-screen',seed,60,exe);
    const trace=csv(path.join(dest,'traces',name+'.csv'));
    const row=csv(path.join(dest,'cases.csv')).find(r=>r.case===name);
    return {dest,trace,choices:trace.filter(x=>x.event==='decision'),
        result:{pass:row.pass==='1'&&row.fault==='0'&&stallPass(row),fault:+row.fault,seconds:+row.simulated_s,
            clearance_bound_mm:+row.min_clearance_mm,stall_s:+row.max_stall_controls*.02,cells:+row.unique_cells}};
}
const bindings=read(path.join(study,'bound.json'));
function verify(){for(const b of bindings)assert.equal(hash(path.resolve(repo,b.file)),b.sha256,b.file);}
verify();fs.mkdirSync(output);
const arms=[];
for(const temp of [1,.5]){
    const source=path.join(study,String(temp)),training=path.join(source,'training'),dest=path.join(output,String(temp));
    fs.mkdirSync(dest);
    const partial=path.join(source,'optimizer-1.bin'),trained=path.join(training,'optimizer-1.bin');
    const origin=path.join(training,'actor-0.bin'),saved=path.join(training,'actor-1.bin');
    const b=optimizer(partial),a=optimizer(trained),r=replay(b,a);
    assert.equal(hash(saved),read(path.join(source,'step-1.json')).fixed.actor);
    assert.equal(hash(origin),read(path.join(source,'step-0.json')).fixed.actor);
    const withFile=path.join(dest,'with.bin'),withoutFile=path.join(dest,'without.bin');
    writeActor(withFile,saved,a.w,r.full);writeActor(withoutFile,saved,a.w,r.without);
    const [base,actual,withM,withoutM]=await Promise.all(
        [['original',origin],['updated',saved],['reconstructed',withFile],['counterfactual',withoutFile]].map(([label,actor])=>swim(dest,label,actor)));
    for(const [sw,stage] of [[base,'step-0'],[actual,'step-1']])
        for(const file of ['starts.csv','cases.csv','initial-physical-states.bin'])
            assert.equal(hash(path.join(sw.dest,file)),hash(path.join(source,'screen',stage,'approach/75',file)));
    const i=actual.choices.findIndex((v,j)=>base.choices[j]?.action!==v.action);
    assert(i>=0);const original=base.choices[i],updated=actual.choices[i];
    for(const sw of [actual,withM,withoutM]){
        assert.deepEqual(sw.choices.slice(0,i).map(x=>x.action),base.choices.slice(0,i).map(x=>x.action));
        for(const k of ['control','time_s','x_m','y_m','z_m','rolling_speed_mm_s','clearance_bound_mm'])
            assert.equal(sw.choices[i][k],original[k]);
    }
    assert.deepEqual(withM.choices.map(x=>x.action),actual.choices.map(x=>x.action));assert.deepEqual(withM.result,actual.result);
    const swap=[+original.control,+updated.action,+original.action];
    const [rescue,induce]=await Promise.all([swim(dest,'updated-one-request',saved,swap),
        swim(dest,'original-one-request',origin,[swap[0],swap[2],swap[1]])]);
    arms.push({temp,control:+original.control,time_s:+original.time_s,speed:+original.rolling_speed_mm_s,
        clearance_mm:+original.clearance_bound_mm,original:distribution(original,temp),updated:distribution(updated,temp),
        with:distribution(withM.choices[i],temp),without:distribution(withoutM.choices[i],temp),
        outcomes:{original:base.result,updated:actual.result,reconstructed:withM.result,without:withoutM.result,
            rescue:rescue.result,induce:induce.result},max_weight_error:r.error,nonidentical_weights:r.unequal,
        estimated_max_weight_uncertainty_from_moment_rounding:r.roundingBound,
        inputs:[partial,trained,origin,saved,exe].map(file=>({file:path.relative(repo,file),sha256:hash(file)}))});
}
verify();fs.writeFileSync(path.join(output,'results.json'),JSON.stringify(arms,null,2)+'\n',{flag:'wx'});
console.log(JSON.stringify(arms.map(a=>[a.temp,a.time_s,a.original.greedy,a.updated.greedy,a.without.greedy,a.outcomes,a.nonidentical_weights])));

import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import {execFile} from 'node:child_process';
import {promisify} from 'node:util';
import {gait,hash,motor,repo} from './shore-boundary-run.mjs';
import {csv} from './publication.mjs';
const run=promisify(execFile), ev=path.join(repo,'assets/research-evidence');
const prior=path.join(ev,'pond-flexible-tail-independent-speed-rate-v1'),root=path.join(ev,'pond-flexible-tail-independent-forecast-credit-v1');
const trainer=path.join(ev,'pond-flexible-tail-request-early-v1/data/training');
const exe=path.join(repo,'build/flexible-tail/forecast-credit-v1/Release/request_bank_swap_audit.exe');
const read=f=>JSON.parse(fs.readFileSync(f)), save=(f,x)=>fs.writeFileSync(f,JSON.stringify(x,null,2)+'\n',{flag:'wx'});
const bindings=[...read(path.join(prior,'protocol.json')).protected,...read(path.join(trainer,'../checkpoint-hashes.json')).filter(x=>x.file.endsWith('optimizer-1.bin'))];
const verify=()=>bindings.forEach(b=>assert.equal(hash(path.resolve(repo,b.file)),b.sha256));
const numeric=file=>csv(file).map(row=>Object.fromEntries(Object.entries(row).map(([k,v])=>[k,+v])));
const sum=a=>a.reduce((x,y)=>x+y,0), mean=a=>sum(a)/a.length;
const gamma=.994,lambda=.98;
function score(rows){
    const earned=sum(rows.map((r,t)=>gamma**t*r.reward));
    const gae=sum(rows.map((r,t)=>(gamma*lambda)**t*(r.reward+gamma*r.Vnext-r.V)));
    return {earned,gae,stop:rows.at(-1).fault!==0};
}
function paired(xs){
    const avg=mean(xs),se=Math.sqrt(sum(xs.map(x=>(x-avg)**2))/(xs.length*(xs.length-1)));
    return {mean:avg,low:avg-2.13145*se,high:avg+2.13145*se};
}
verify();fs.mkdirSync(root);
save(path.join(root,'inputs.json'),{bindings,executable:hash(exe),gamma,lambda,common_streams:16,decision_steps:24});
const old=read(path.join(prior,'results.json')).results,summary=[];
for(const depth of [72,75,80])for(const name of ['approach_cw','approach_ccw']){
    const src=path.join(prior,String(depth)),states=path.join(src,'baseline/states');
    const [state]=fs.readdirSync(states).filter(f=>f.startsWith(name+'-c120-'));
    const base=old.filter(x=>x.depth===depth&&x.name===name);
    assert.equal(base.length,4);assert(base.every(x=>x.stateHash===hash(path.join(states,state))));
    const dir=path.join(root,depth+'-'+name);
    await run(exe,['forecast-credit',gait,motor,path.join(states,state),trainer,dir],{cwd:repo,windowsHide:true,timeout:60000});
    const forecast=numeric(path.join(dir,'forecast.csv')),cal=numeric(path.join(dir,'calibration.csv'));
    const greedy=numeric(path.join(dir,'rep--1.csv'));
    const samples=Array.from({length:16},(_,i)=>numeric(path.join(dir,'rep-'+i+'.csv')));
    const best=forecast.reduce((x,y)=>x.prob>y.prob?x:y);
    assert(state.endsWith('-a'+best.action+'.bin'));assert(Math.abs(sum(forecast.map(f=>f.prob))-1)<1e-5);
    const branches=base.map(b=>{
        const g=greedy.filter(r=>r.first===b.id),end=g.at(-1);
        assert.equal(end.fault,b.fault);assert.equal((end.substeps+1920)/800,b.time_s);
        assert(Math.abs(end.min_motor_gap_mm-b.minimum_bound_mm)<1e-5);
        const original=numeric(path.join(src,name,'action-'+b.id+'.csv')).slice(1);
        assert.deepEqual(g.map(r=>r.action),original.map(r=>r.action));
        const sample=samples.map(rows=>score(rows.filter(r=>r.first===b.id)));
        return {id:b.id,forecast:forecast[b.id],cal:cal.filter(c=>c.action===b.id),clearance:b.minimum_bound_mm,
            motion24:g.slice(0,30).at(-1).min_motor_gap_mm,initial_reward:g[0].reward,greedy19:score(g.slice(0,24)),
            full:score(g).earned,sampled19:{earned:mean(sample.map(x=>x.earned)),gae:mean(sample.map(x=>x.gae)),stops:sample.filter(x=>x.stop).length},sample};
    });
    const pairs=[5,10].map(id=>{
        const minus=branches.find(x=>x.id===id),plus=branches.find(x=>x.id===id+4);
        const [safer,other]=plus.clearance>minus.clearance?[plus,minus]:[minus,plus];
        const dif=k=>paired(safer.sample.map((v,i)=>v[k]-other.sample[i][k]));
        return {speed:id===5?8:12,safer:safer.id,sampled_reward_delta:dif('earned'),sampled_gae_delta:dif('gae')};
    });
    summary.push({depth,name,best:best.action,negative_mass:sum(forecast.filter(f=>f.action%5<2).map(f=>f.prob)),
        positive_mass:sum(forecast.filter(f=>f.action%5>2).map(f=>f.prob)),branches,pairs});
}
verify();save(path.join(root,'results.json'),summary);

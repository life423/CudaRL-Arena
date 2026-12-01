// Descriptive crossover on already screened checkpoints. This has no role in selection.
import fs from 'node:fs';
import path from 'node:path';
import assert from 'node:assert/strict';
import {repo,evaluate,hash} from './shore-boundary-run.mjs';
import {csv,stallPass} from './publication.mjs';
const data=path.join(repo,'assets/research-evidence/pond-flexible-tail-temperature-v1/data');
const read=f=>JSON.parse(fs.readFileSync(f));
const study=read(path.join(data,'result.json')),step=study.arms[0].scores.at(-1).step;
const safe=r=>r.fault==='0'&&r.pass==='1'&&+r.min_clearance_mm>0&&stallPass(r);
const exe=path.join(repo,'build/flexible-tail/temperature-v1/native/Release/request_sampled_temperature.exe');
const sets=[];
for(const train of [1,.5])for(const temp of [1,.5]){
    const dir=path.join(data,String(train)),actor=path.join(dir,'training','actor-'+step+'.bin');
    const scores=study.arms.find(a=>a.temp===train).scores.at(-1);
    assert.equal(scores.step,step);assert.equal(hash(actor),scores.fixed.actor);
    const cases=[];
    for(const seed of [0x74bd1121,0x74bd1122]){
        const groups=await Promise.all([72,75,80].map(async mm=>{
            const reference=path.join(dir,'sampled','step-'+step,String(seed),String(mm));
            const dest=temp===train?reference:path.join(dir,'crossover',String(seed),String(mm));
            if(dest!==reference)await evaluate(actor,mm,dest,temp===1?'--sampled-warm':'--sampled-cool',seed,75,exe);
            assert.equal(hash(path.join(reference,'starts.csv')),hash(path.join(dest,'starts.csv')));
            return csv(path.join(dest,'cases.csv')).map(r=>({seed,mm,name:r.case,interior:r.suite==='interior',safe:safe(r),fault:+r.fault}));
        }));
        cases.push(...groups.flat());
    }
    sets.push({train,temp,step,bank:cases.filter(c=>!c.interior&&c.safe).length,
        interior:cases.filter(c=>c.interior&&c.safe).length,protective_stops:cases.filter(c=>c.fault===2).length,cases});
}
const pairs=[1,.5].map(temp=>{
    const [warm,cool]=[1,.5].map(train=>sets.find(s=>s.train===train&&s.temp===temp).cases.filter(c=>!c.interior));
    return {temp,both:warm.filter((c,i)=>c.safe&&cool[i].safe).length,
        only_warm:warm.filter((c,i)=>c.safe&&!cool[i].safe).length,only_cool:warm.filter((c,i)=>!c.safe&&cool[i].safe).length};
});
for(const b of read(path.join(data,'bound.json')))assert.equal(hash(path.resolve(repo,b.file)),b.sha256,b.file);
fs.writeFileSync(path.join(data,'crossover.json'),JSON.stringify({sets,pairs},null,2)+'\n',{flag:'wx'});
console.log(JSON.stringify({scores:sets.map(({cases,...s})=>s),pairs}));

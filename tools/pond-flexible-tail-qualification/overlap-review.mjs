// Independently replay credit arithmetic from recorded PPO batches. No simulation or learning.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import {gunzipSync,gzipSync} from 'node:zlib';
import {createHash} from 'node:crypto';
import path from 'node:path';
import {pathToFileURL} from 'node:url';
import {repo,hash} from './shore-boundary-run.mjs';
import {csv,continuousPass} from './publication.mjs';
import {validateLane} from './long-memory-review.mjs';

const evidence=path.join(repo,'assets/research-evidence');
const root=path.join(evidence,'pond-flexible-tail-overlap-v1');
const previous=path.join(evidence,'pond-flexible-tail-long-memory-v1');
const data=path.join(root,'data'),training=path.join(data,'training');
const json=file=>JSON.parse(fs.readFileSync(file,'utf8').replace(/^\uFEFF/,''));
const n=1024,steps=24,rows=n*steps;
const total=(xs,f)=>xs.reduce((s,x)=>s+Number(f(x)),0);
const mean=(xs,f)=>xs.length?total(xs,f)/xs.length:null;
const close=(a,b,tol=1e-4)=>assert(Math.abs(a-b)<tol,`Expected ${a} near ${b}`);

// Sum TD residuals forward, independently of the trainer's backwards pass.
export function estimate(trace,index,stride,horizon){
    let result=0,weight=1,used=0;
    for(let t=0;t<horizon;t++){
        const r=trace[index+t*stride];
        assert([0,1].includes(r.done));
        result+=weight*(r.reward+.994*r.next_value-r.value);
        used++;
        if(r.done){assert.equal(r.next_value,0);break;}
        weight*=.994*.98;
    }
    return {result,used};
}
function scores(xs){
    function clustered(f){
        if(!xs.length)return null;
        const avg=mean(xs,f),clusters=new Map();
        for(const x of xs)clusters.set(x.lane,(clusters.get(x.lane)??0)+f(x)-avg);
        const g=clusters.size;
        const se=g>1?Math.sqrt(g/(g-1)*total([...clusters.values()],s=>s*s))/xs.length:null;
        return {mean:avg,se,lanes:g};
    }
    return {n:xs.length,straight:total(xs,x=>x.straight),greedy:total(xs,x=>x.greedy),
        old_seconds:.8*mean(xs,x=>x.before),new_seconds:.8*mean(xs,x=>x.after),
        old_score:clustered(x=>x.old),rolling_score:clustered(x=>x.rolling),change:clustered(x=>x.rolling-x.old)};
}
export function auditBatch(batch,writeComparison=false){
    const dir=path.join(training,'batch-'+batch);
    const mem=csv(path.join(dir,'memory.csv'));
    const prev=csv(path.join(batch===1?path.join(previous,'data/training/history-7'):path.join(training,'batch-'+(batch-1)),'memory.csv'));
    const future=csv(path.join(dir,'continuation/memory.csv'));
    assert.equal(mem.length,n);assert.equal(prev.length,n);assert.equal(future.length,n);
    for(const [i,r] of mem.entries()){
        assert.equal(+r.lane,i);validateLane(r,prev[i]);
        for(const k of ['generation','ended','visits','decisions'])assert.equal(r['after_'+k],future[i]['before_'+k]);
    }
    const trace=csv(path.join(dir,'credit.csv'));
    const signals=csv(path.join(dir,'signal.csv'));
    assert.equal(trace.length,47*n);assert.equal(signals.length,rows);
    const ref=batch===1?csv(path.join(previous,'data/training/batch-1/signal.csv')):null;
    for(const [i,r] of trace.entries()){
        for(const k of Object.keys(r)){
            if(i>=rows && ['rolling_gae','old_gae','return'].includes(k)){assert.equal(r[k],'');continue;}
            assert(r[k].trim()&&Number.isFinite(+r[k]),k);r[k]=+r[k];
        }
        assert.equal(r.eligible,Number(i<rows));
        assert.equal(r.t*n+r.lane,i);
        if(i>=n&&!trace[i-n].done)assert.equal(trace[i-n].next_value,r.value);
        assert(Number.isInteger(r.action)&&r.action>=0&&r.action<15&&r.old_logp<=0);
    }
    const train=trace.slice(0,rows);
    // The first native logger omitted the lane offset when writing the unused
    // old_gae column. Never consume it as a target. Regenerate the control
    // from each lane's recorded rewards, state values and episode endings.
    for(const [i,r] of train.entries())r.original=estimate(trace,i,n,steps-r.t);
    if(writeComparison){
        const values=['lane,t,old_gae,rolling_gae',...train.map(r=>[r.lane,r.t,r.original.result,r.rolling_gae].join(','))];
        fs.writeFileSync(path.join(root,'verified-advantages-'+batch+'.csv.gz'),gzipSync(values.join('\n')+'\n'),{flag:'wx'});
    }
    const avg=mean(train,r=>r.original.result),std=Math.sqrt(mean(train,r=>(r.original.result-avg)**2));
    const rollingMean=mean(train,r=>r.rolling_gae),rollingStd=Math.sqrt(mean(train,r=>(r.rolling_gae-rollingMean)**2));
    const output=[];
    for(const [i,r] of train.entries()){
        const s=signals[i];
        assert.equal(+s.truncated,0);
        for(const k of ['lane','t','action','reward','done'])assert.equal(r[k],+s[k]);
        if(ref){
            for(const k in s)if(!['adv','adv_norm'].includes(k))assert.equal(s[k],ref[i][k],k);
            close(r.original.result,+ref[i].adv);
        }
        const a=r.original,b=estimate(trace,i,n,steps);
        close(b.result,r.rolling_gae);close(r.rolling_gae,+s.adv);
        close((r.rolling_gae-rollingMean)/(rollingStd+1e-8),+s.adv_norm);
        close(r.rolling_gae+r.value,r.return);
        const straight=r.action%5===2;
        const coef=2*(Number(straight)-Number(s.p_straight));
        const ahead=['near','far'].some(k=>+s[k+'_ahead']===1&&Math.max(+s[k+'_left'],+s[k+'_right'])<1);
        output.push({lane:r.lane,depth:+s.depth,group:s.group,straight,greedy:+s.greedy%5===2,
            before:a.used,after:b.used,old:coef*(a.result-avg)/(std+1e-8),rolling:coef*s.adv_norm,ahead});
    }
    return output;
}
export function review(writeComparison=false){
    const result=json(path.join(data,'result.json'));
    assert(result.steps>0&&result.steps<=16);
    assert.equal(result.batches.length,Math.ceil(result.steps/4));
    assert.equal(result.selected,result.scores.filter(x=>x.step&&x.retained).at(-1)?.step??null);
    for(const p of json(path.join(data,'bindings.json')).pins){
        const original=p.file.replaceAll('\\','/')==='tools/pond-flexible-tail-chooser/overlap-credit.cuh';
        const digest=original?createHash('sha256').update(gunzipSync(fs.readFileSync(path.join(root,'compiled-overlap-credit.cuh.gz')))).digest('hex').toUpperCase():hash(path.resolve(repo,p.file));
        assert.equal(digest,p.sha256,p.file);
    }
    for(const p of result.hashes)assert.equal(hash(path.join(training,p.file)),p.sha256,p.file);
    const batches=result.batches.map((_,i)=>auditBatch(i+1,writeComparison));
    const all=batches.flat(),novel=all.filter(x=>x.ahead);
    const work=result.batches.flatMap(b=>[b,b.continuation]);
    const report={
        method:'Straight score is the normalized advantage contribution to the common zero-rate bias at collection, before entropy, Adam or later passes. Old score reuses the identical prefix, with credit cut at its original boundary. Only the first batch exactly matches the previous experiment.',
        optimizer_steps:result.steps,selected:result.selected,primary:scores(all),novel:scores(novel),
        by_depth:Object.fromEntries([72,75,80].map(mm=>[mm,scores(all.filter(x=>x.depth===mm))])),
        by_practice:Object.fromEntries(['moving','tangent','interior'].map(group=>[group,scores(all.filter(x=>x.group===group))])),
        by_batch:batches.map(b=>({all:scores(b),novel:scores(b.filter(x=>x.ahead))})),
        timing:{wall_s:result.elapsed_s,assess_s:total(result.scores,r=>r.assessment_s),collection_s:total(work,r=>r.collection_s),
            physics_s:total(work,r=>r.physics_ms)/1000,inference_and_observations_s:total(work,r=>r.observation_inference_ms)/1000,
            simulated:total(work,r=>r.decisions),terminals:total(work,r=>r.endings),simulated_substeps:total(work,r=>r.attempted_substeps)}
    };
    assert.equal(report.timing.simulated,47*n*batches.length);
    assert.equal(total(Object.values(report.by_depth),s=>s.n),all.length);
    if(result.selected){
        const chosen=result.scores[result.selected];
        const hashActor=hash(path.join(training,'actor-'+result.selected+'.bin'));
        assert.equal(hashActor,chosen.fixed.actor);
        const score=json(path.join(root,'candidate-score/scores.json'));
        const receipt=json(path.join(root,'candidate-score/receipt.json'));
        assert.equal(receipt.sha256,hashActor);
        assert.equal(receipt.observations,json(path.join(root,'baseline-score/receipt.json')).observations);
        report.response=score;
        const comparison=json(path.join(root,'comparison.json'));
        const traceReceipt=json(path.join(root,'continuous.receipt.json'));
        assert.equal(comparison.step,result.selected);assert.equal(traceReceipt.inputs[3].sha256,hashActor);
        const cases=csv(path.join(root,'continuous/cases.csv'));
        const floors=[185,195,218,201];
        const previousCases=csv(path.join(previous,'continuous/cases.csv'));
        report.long_swims=cases.map((r,i)=>{
            const trace=path.join('continuous/traces',r.case+'.csv');
            assert.equal(r.case,previousCases[i].case);
            const cur=csv(path.join(root,trace)),before=csv(path.join(previous,trace));
            const keys=Object.keys(before[0]).filter(k=>!k.startsWith('logit'));
            return {case:r.case,finished:continuousPass(r),floor:floors[i],cells:+r.unique_cells,
                previous:+previousCases[i].unique_cells,stall_s:+r.max_stall_controls/50,
                straight:comparison.comparisons[i].straight,decisions:comparison.comparisons[i].decisions,
                same_motion_and_requests:cur.length===before.length&&cur.every((row,j)=>keys.every(k=>row[k]===before[j][k]))};
        });
        assert.equal(report.long_swims.length,4);
        report.coverage=mean(cases,r=>+r.unique_cells/345);
        report.blockers=[];
        if(!chosen.eligible)report.blockers.push('Short development eligibility');
        if(chosen.fixed.depthSigns.length!==6)report.blockers.push('Sustained near-shore movement');
        if(report.coverage<.579)report.blockers.push('Mean coverage');
        for(const r of report.long_swims){
            if(!r.finished)report.blockers.push(r.case+' endurance');
            if(r.cells<r.floor)report.blockers.push(r.case+' coverage');
        }
        // This read-only diagnostic cannot publish. Independent qualification is always separate.
    }
    return report;
}
if(process.argv[1]&&import.meta.url===pathToFileURL(process.argv[1]).href){
    const save=process.argv.includes('--save');
    const text=JSON.stringify(review(save),null,2)+'\n';
    if(save)fs.writeFileSync(path.join(root,'review.json'),text,{flag:'wx'});
    else process.stdout.write(text);
}

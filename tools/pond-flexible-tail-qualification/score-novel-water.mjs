// Match one chooser to the original frozen counterfactual swims. Outcomes
// describe the archived continuation policies, never the new policy's routes.
import assert from 'node:assert/strict';
import {join} from 'node:path';
import {readFileSync,writeFileSync} from 'node:fs';
import {csv} from './publication.mjs';
import {repo,hash} from './shore-boundary-run.mjs';

const target=process.argv[2];
const source=join(repo,'assets/research-evidence/pond-flexible-tail-novel-water-forks-v1/readout');
const summary=JSON.parse(readFileSync(join(source,'summary.json'),'utf8'));
const streams=[0,1,2].map(i=>{
    const name='sample-'+i,path=join(source,name+'.csv');
    assert.equal(hash(path),summary.hashes[name]);
    const records=csv(path);
    assert.equal(records.length,4268);
    return records;
});
const path=join(target,'scores.csv');
const data=csv(path),keys=new Set();
assert.equal(data.length,2134);
const names=['collecting','initial','prior','candidate'];
for(const [i,d] of data.entries()){
    for(const k in d){
        assert(d[k].trim() && Number.isFinite(+d[k]),k);
        d[k]=+d[k];
    }
    for(const model of names){
        const best=d[model+'_best'];
        assert(Number.isInteger(best) && best>=0 && best<15);
        for(const k of ['straight','straight12','preferred']){
            const p=d[model+'_'+k];
            assert(p>=0 && p<=1);
        }
    }
    const key=[d.batch,d.lane,d.slot].join('/');
    assert(!keys.has(key)); keys.add(key);
    d.cells=0;
    for(const s of streams){
        const turn=s[i*2],straight=s[i*2+1];
        for(const r of [straight,turn]){
            for(const k of ['batch','lane','slot','mask'])assert.equal(d[k],+r[k]);
            assert.equal(d.collecting_best,+r.greedy);
        }
        assert.equal(d.preferred,+turn.action);
        assert.equal(12,+straight.action);
        assert(Math.abs(d.collecting_straight12-straight.p_action)<1e-6);
        assert(Math.abs(d.collecting_preferred-turn.p_action)<1e-6);
        d.cells+=straight.cells-turn.cells;
    }
}
const mean=(a,f)=>a.reduce((s,d)=>s+f(d),0)/a.length;
const all=data.filter(d=>d.mask),won=all.filter(d=>d.cells>0),lost=all.filter(d=>d.cells<0),tie=all.filter(d=>!d.cells);
assert.deepEqual([all.length,won.length,lost.length,tie.length],[2115,718,731,666]);
function rates(xs){
    return Object.fromEntries(names.map(m=>[m,{
        n:xs.length,
        straight:mean(xs,d=>d[m+'_straight']),
        straight12:mean(xs,d=>d[m+'_straight12']),
        preferred:mean(xs,d=>d[m+'_preferred']),
        greedyStraight:xs.filter(d=>d[m+'_best']%5===2).length
    }]));
}
// Difference in mean candidate-minus-baseline movement, straight wins minus
// turn wins. Sum residuals per world to account for overlapping decisions.
function comparison(baseline,k){
    const diff=d=>d['candidate_'+k]-d[baseline+'_'+k];
    const byLane=new Map();
    const shift=(xs,sign)=>{
        const avg=mean(xs,diff);
        for(const d of xs)byLane.set(d.lane,(byLane.get(d.lane)??0)+sign*(diff(d)-avg)/xs.length);
        return avg;
    };
    const winShift=shift(won,1),lossShift=shift(lost,-1),change=winShift-lossShift;
    const n=byLane.size;
    const se=Math.sqrt(n/(n-1)*[...byLane.values()].reduce((s,x)=>s+x*x,0));
    return {winShift,lossShift,change,lanes:n,ci95:[change-1.96*se,change+1.96*se]};
}
const selectivity=Object.fromEntries(names.slice(0,-1).map(base=>[base,{
    straight:comparison(base,'straight'),straight12:comparison(base,'straight12')
}]));
const result={
    design:'Mean probability at temperature 0.5, grouped by archived three-stream new-cell advantage. Outcomes use old policies. These are training states.',
    collecting:'Archived batch policy, steps 0,4,8,12',initial:'Split checkpoint 2',prior:'Long-memory step 16',
    originalSummary:hash(join(source,'summary.json')),scores:hash(path),
    all:rates(all),straightGains:rates(won),turnGains:rates(lost),ties:rates(tie),selectivity
};
writeFileSync(join(target,'scores.json'),JSON.stringify(result,null,2)+'\n',{flag:'wx'});
console.log(JSON.stringify({candidate:result.all.candidate,selectivity:selectivity.prior.straight,versusStart:selectivity.initial.straight}));

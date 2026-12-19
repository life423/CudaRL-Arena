// Offline, paired straight vs preferred turn. No network evaluations or training.
import assert from 'node:assert/strict';
import {join} from 'node:path';
import {readFileSync, writeFileSync} from 'node:fs';
import {csv} from './publication.mjs';
import {repo,hash} from './shore-boundary-run.mjs';

const evidence=join(repo,'assets/research-evidence');
const source=join(evidence,'pond-flexible-tail-long-memory-v1/data/training');
const folder=join(evidence,'pond-flexible-tail-novel-water-forks-v1',process.argv.slice(2).find(x=>x!=='--verify')??'readout');
const file=name=>join(folder,name+'.csv');
const mean=(xs,f)=>xs.length?xs.reduce((sum,x)=>sum+f(x),0)/xs.length:null;
const count=(xs,f)=>xs.filter(f).length;
const delta=(x,k)=>x.straight[k]-x.turn[k];
const margin=1e-4;
const sign=x=>Math.abs(x)<=margin?0:Math.sign(x);
const rows=Array.from({length:4},(_,b)=>csv(join(source,'batch-'+(b+1),'signal.csv')));
const streams=['sample-0','sample-1','sample-2','greedy'];
const receipt=JSON.parse(readFileSync(folder+'.receipt.json','utf8').replace(/^\uFEFF/,''));
assert(receipt.exit===0 && receipt.inputs_verified && receipt.optimizer_steps===0);
const validation=csv(file('validation'))[0];
assert(+validation.rows===16896 && +validation.selected===2134 && !+validation.changed_draws && !+validation.changed_argmax);
const matched={count:0,straight:0,maxRewardError:0,maxGaeError:0};
const id=r=>[r.batch,r.lane,r.slot].join('/');
function parse(name){
    const input=csv(file(name)),keys=new Set(),pairs=[];
    assert.equal(input.length,4268);
    for(const r of input){
        for(const k in r){
            assert(r[k].trim() && Number.isFinite(+r[k]),'Bad number '+k);
            r[k]=+r[k];
        }
        assert(Math.abs(r.discounted-r.transport-r.visit-r.stall-r.regional-r.tangent-r.stop)<1e-5);
        assert.equal(r.cut_steps,24-r.slot);
        r.stopped=Number(r.stop_code!==0);
    }
    for(let i=0;i<input.length;i+=2){
        const turn=input[i], straight=input[i+1];
        for(const key of ['batch','lane','slot','V','mask','previous','depth','greedy','logged_adv'])
            assert.equal(turn[key],straight[key]);
        assert(!keys.has(id(turn)));keys.add(id(turn));
        const {batch,lane,slot,depth,greedy,mask,previous}=turn;
        const log=rows[batch-1][slot*1024+lane];
        assert(turn.action===greedy && [10,11,14].includes(greedy) && straight.action===12);
        assert(+log.lane===lane && +log.t===slot && +log.greedy===greedy && +log.depth===depth);
        const ahead=k=>+log[k+'_ahead']>Math.max(+log[k+'_left'],+log[k+'_right']);
        assert(ahead('near')||ahead('far'));
        assert.equal(mask,Number(ahead('near')&&+log.near_ahead===1)+2*Number(ahead('far')&&+log.far_ahead===1));
        const factual=[turn,straight].find(x=>x.action===+log.action);
        if(name==='sample-0' && factual){
            ++matched.count;
            if(factual===straight)++matched.straight;
            matched.maxRewardError=Math.max(matched.maxRewardError,Math.abs(factual.immediate-log.reward));
            matched.maxGaeError=Math.max(matched.maxGaeError,Math.abs(factual.cut_gae-log.adv));
        }
        pairs.push({batch,lane,slot,depth,greedy,mask,previous,log,turn,straight});
    }
    return pairs;
}
const [first,second,third,greedy]=streams.map(parse);
assert(matched.count>0 && matched.maxRewardError<1e-5 && matched.maxGaeError<1e-4);
const sampled=first.map((pair,i)=>{
    const same=[pair,second[i],third[i]];
    assert(same.every(x=>id(x)===id(pair)));
    const average=arm=>Object.fromEntries(Object.keys(pair[arm]).map(k=>[k,mean(same,x=>x[arm][k])]));
    return {...pair,straight:average('straight'),turn:average('turn')};
});

// A lane persists across batches and neighboring forks share much of a trajectory.
// Average repetitions within a state, then cluster paired differences by lane.
function estimate(xs,fn){
    const d=mean(xs,fn),byLane=new Map();
    for(const x of xs)byLane.set(x.lane,(byLane.get(x.lane)??0)+fn(x)-d);
    const n=byLane.size;
    const se=n>1?Math.sqrt([...byLane.values()].reduce((s,x)=>s+x*x,0)*n/(n-1))/xs.length:null;
    return {delta:d,ci95:se===null?null:[d-1.96*se,d+1.96*se]};
}
function metric(xs,k){
    const wins=count(xs,x=>sign(delta(x,k))>0),losses=count(xs,x=>sign(delta(x,k))<0);
    return {n:xs.length,straight:mean(xs,x=>x.straight[k]),turn:mean(xs,x=>x.turn[k]),
        ...estimate(xs,x=>delta(x,k)),wins,ties:xs.length-wins-losses,losses};
}
function group(xs,full=false){
    const keys=['discounted','cells','cut_gae'];
    if(full)keys.push('p_action','immediate','first_turn','first_mm','path_mm','turn','total','transport','visit','regional',
        'tangent','stall','stop','slow_s','stopped','cut_steps','cut_discounted','cut_value','gae24','final_value','bootstrapped');
    const metrics=Object.fromEntries(keys.map(k=>[k,metric(xs,k)]));
    const probes=Object.fromEntries([80,240].map((d,i)=>['hit'+d,metric(xs.filter(x=>x.mask&(1<<i)),'hit'+d)]));
    return {n:xs.length,lanes:new Set(xs.map(x=>x.lane)).size,...metrics,...probes};
}
function audit(data){
    const xs=data.filter(x=>x.mask);
    assert.equal(xs.length,2115);
    const splits=(k,values)=>Object.fromEntries(values.map(v=>[v,group(xs.filter(x=>x[k]===v))]));
    const more=xs.filter(x=>delta(x,'cells')>margin), fewer=xs.filter(x=>delta(x,'cells')< -margin);
    const missed=more.filter(x=>delta(x,'cut_gae')< -margin);
    const creditByTimeLeft=[6,12,18,24].map(end=>{
        const part=more.filter(x=>x.turn.cut_steps>end-6 && x.turn.cut_steps<=end);
        return {maxSeconds:end*.8,n:part.length,original:metric(part,'cut_gae'),full:metric(part,'gae24')};
    });
    const rank=k=>['discounted','cut_discounted','cut_gae','gae24','bootstrapped'].map(other=>{
        const clear=xs.filter(x=>sign(delta(x,k))&&sign(delta(x,other)));
        return {against:other,decisive:clear.length,opposed:count(clear,x=>sign(delta(x,k))!==sign(delta(x,other)))};
    });
    const logged=xs.filter(x=>+x.log.action%5===2);
    const signal=x=>2*(Number(+x.log.action%5===2)-x.log.p_straight)*x.log.adv_norm;
    return {
        unvisited:group(xs,true), olderOnly:group(data.filter(x=>!x.mask)), allSelected:group(data),
        afterTurn:group(xs.filter(x=>x.previous%5!==2),true),afterStraight:group(xs.filter(x=>x.previous%5===2)),
        afterSameDirection:group(xs.filter(x=>(x.previous%5-2)*(x.greedy%5-2)>0),true),
        byDepth:splits('depth',[72,75,80]), byPreferredAction:splits('greedy',[10,11,14]),
        byBatch:splits('batch',[1,2,3,4]), byProbeMask:splits('mask',[1,2,3]),
        absoluteFirstCourseDifference:mean(xs,x=>Math.abs(delta(x,'first_turn'))),
        immediateWithinOneThousandth:count(xs,x=>Math.abs(delta(x,'immediate'))<.001),
        moreCellsStraight:group(more,true),moreCellsTurn:group(fewer,true),
        missedStraightCredit:group(missed,true),creditByTimeLeft,
        moreHits80Straight:group(xs.filter(x=>delta(x,'hit80')>margin),true),
        moreHits80Turn:group(xs.filter(x=>delta(x,'hit80')< -margin),true),
        // Same full-horizon return, then shorten it to the original boundary,
        // then add the learned bootstrap and GAE. Keep the denominator visible.
        creditOnStraightWins:group(xs.filter(x=>delta(x,'discounted')>margin),true),
        creditOnTurnWins:group(xs.filter(x=>delta(x,'discounted')< -margin),true),
        rankVsCells:rank('cells'),rankVsReward:rank('discounted'),
        actualTraining:{sampledStraight:logged.length,sampledStraightAt12:count(logged,x=>+x.log.action===12),
            sampledPreferred:count(xs,x=>+x.log.action===x.greedy),
            meanStraightAnySpeed:mean(xs,x=>+x.log.p_straight),initialStraightBiasScore:estimate(xs,signal)}
    };
}
const summary={source:'pond-flexible-tail-long-memory-v1',receipt,validation,matched,margin,
    hashes:Object.fromEntries([...streams,'validation'].map(name=>[name,hash(file(name))])),
    sampled:audit(sampled),greedy:audit(greedy),
    separateDraws:[first,second,third].map(stream=>group(stream.filter(x=>x.mask),true))};
const compact=(key,v)=>typeof v==='number'?Number(v.toPrecision(8)):v;
const result=JSON.stringify(summary,compact,2)+'\n';
if(process.argv.includes('--verify'))assert.equal(readFileSync(join(folder,'summary.json'),'utf8').replaceAll('\r',''),result);
else writeFileSync(join(folder,'summary.json'),result,{flag:'wx'});
console.log(JSON.stringify({matched,unvisited:summary.sampled.unvisited.discounted,gae:summary.sampled.unvisited.cut_gae},compact));

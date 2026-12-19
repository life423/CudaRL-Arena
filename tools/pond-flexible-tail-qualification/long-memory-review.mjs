// Post-run verification only. Never writes to the trainer or the application.
import assert from 'node:assert/strict';
import path from 'node:path';
import {execFileSync} from 'node:child_process';
import {createHash} from 'node:crypto';
import {gunzipSync} from 'node:zlib';
import {existsSync,readFileSync} from 'node:fs';
import {pathToFileURL} from 'node:url';
import {hash,repo} from './shore-boundary-run.mjs';
import {csv,continuousPass} from './publication.mjs';
import {compareFrozen,readCheckpoint} from './paired-frozen.mjs';

const evidence=path.join(repo,'assets/research-evidence');
const root=path.join(evidence,'pond-flexible-tail-long-memory-v1');
const data=path.join(root,'data'),training=path.join(data,'training');
const json=file=>JSON.parse(readFileSync(file,'utf8'));
const sum=(a,f)=>a.reduce((s,v)=>s+f(v),0);
const mean=(a,f)=>a.length?sum(a,f)/a.length:null;
const count=(a,f)=>a.filter(f).length;
const fields=['generation','ended','decisions','visits'];
const state=(r,prefix)=>fields.map(key=>+r[prefix+'_'+key]);

// The closed studies predate live autostart and overlapping GAE. Recover the
// exact audited sources only. Weights and native libraries stay local.
const viewerRevision='1a040bfe7ef9c179473933f28b1eba67cb3de438';
const viewerSources=new Set(['flexible-tail-preview/flexible_tail_preview.gd',
    'flexible-tail-preview/flexible_tail_preview.tscn']);
export function historicalInputHash(file,expected){
    const local=path.resolve(repo,file);
    if(/^tools\/pond-flexible-tail-(chooser\/(train\.cu|request-early-checkpoints\.cu|request-split\.cu|straight-credit\.cuh)|qualification\/straight-credit-run\.mjs)$/.test(file.replaceAll('\\','/'))){
        if(existsSync(local)&&hash(local)===expected)return expected;
        const snapshot=path.join(evidence,'pond-flexible-tail-overlap-v1/pre-overlap-inputs.json.gz');
        const old=JSON.parse(gunzipSync(readFileSync(snapshot)).toString())[expected];
        if(typeof old==='string')return createHash('sha256').update(old).digest('hex').toUpperCase();
    }
    if(!viewerSources.has(file))return hash(local);
    if(existsSync(local)&&hash(local)===expected)return expected;
    const source=execFileSync('git',['show',viewerRevision+':'+file],
        {cwd:repo,windowsHide:true,timeout:10000});
    return createHash('sha256').update(source).digest('hex').toUpperCase();
}

export function validateLane(r,previous){
    const a=state(r,'before'),b=state(r,'after'),n=+r.terminals;
    assert([...a,...b,n].every(v=>Number.isSafeInteger(v)&&v>=0));
    if(previous)assert.deepEqual(a,state(previous,'after'),'World changed at rollout boundary');
    assert(a[1]<=1&&b[1]<=1&&n<=24&&b[1]<=n);
    assert.equal(b[0],a[0]+a[1]+n-b[1],'Unaccounted episode reset');
    if(a[0]===b[0]){
        assert.equal(b[2],a[2]+24,'Lost decision history');
        assert(b[3]>=a[3],'Lost credited water');
    }
    if(b[0]>a[0])assert(b[2]>=1&&b[2]<=24,'Invalid new episode length');
    assert(+r.ahead_either<=24&&+r.ahead_either>=Math.max(+r.ahead80,+r.ahead240));
    assert(+r.ahead_either<=+r.ahead80 + +r.ahead240);
}
export function waveSummary(dir,firstDraw,previous){
    const lanes=csv(path.join(dir,'memory.csv'));
    const [work]=csv(path.join(dir,'rollout.csv')),[a]=csv(path.join(dir,'collection.csv'));
    assert.deepEqual([lanes.length,+work.worlds,+work.decisions,+work.first_draw],[1024,1024,24576,firstDraw]);
    assert.equal(+a.rows,24576);
    for(const [i,r] of lanes.entries()){
        assert.equal(+r.lane,i);
        validateLane(r,previous?.[i]);
    }
    const failures=sum(lanes,v=>+v.terminals);
    assert.equal(failures,+a.endings);
    assert.equal(+work.attempted_substeps-(+work.accepted_substeps),failures);
    const live=lanes.filter(v=>v.after_ended==='0');
    const summary={first_draw:firstDraw,worlds:lanes.length,decisions:+a.rows,terminals:failures,
        same_generation:count(lanes,v=>v.before_generation===v.after_generation),
        active_worlds:live.length,at_least_120s:count(live,v=>+v.after_decisions>=150),
        at_least_180s:count(live,v=>+v.after_decisions>=225),
        at_least_240s:count(live,v=>+v.after_decisions>=300),
        max_request_age_s:Math.max(...live.map(v=>+v.after_decisions))*8/10,
        mean_credited_cells_active:mean(live,v=>+v.after_visits),
        ahead:sum(lanes,v=>+v.ahead_either),sector_ahead:sum(lanes,v=>+v.sector_ahead)};
    return {lanes,summary};
}
const newer=r=>['near','far'].some(p=>+r[p+'_ahead']>Math.max(+r[p+'_left'],+r[p+'_right']));
const straight=r=>+r.action%5===2;
function stats(rows){
    const chosen=rows.filter(straight),turn=rows.filter(r=>!straight(r));
    const score=r=>(Number(straight(r))-Number(r.p_straight))*Number(r.adv_norm)*2;
    const center=mean(rows,score),residual=new Map();
    for(const r of rows)residual.set(r.lane,(residual.get(r.lane)??0)+score(r)-center);
    const g=residual.size;
    return {n:rows.length,lanes:g,straight:chosen.length,straight_top:count(rows,r=>+r.greedy%5===2),
        p_straight:mean(rows,r=>+r.p_straight),straight_adv:mean(chosen,r=>+r.adv_norm),
        turn_adv:mean(turn,r=>+r.adv_norm),straight_score:center,
        lane_se:g>1?Math.sqrt(g/(g-1)*sum([...residual.values()],x=>x*x))/rows.length:null};
}
function pooled(r){
    return {all:stats(r),ahead:stats(r.filter(newer)),by_depth:Object.fromEntries([72,75,80].map(d=>{
        const at=r.filter(v=>+v.depth===d);return [d,{n:at.length,ahead:stats(at.filter(newer))}];
    }))};
}
function readBatches(folder,n){
    return Array.from({length:n},(_,i)=>csv(path.join(folder,'batch-'+(i+1),'signal.csv')));
}
function probabilities(r){
    const z=Array.from({length:15},(_,i)=>Number(r['logit'+i]||NaN));
    assert(z.every(Number.isFinite));
    const peak=Math.max(...z),zero=Math.max(z[2],z[7],z[12]);
    const w=z.map(x=>Math.exp(2*(x-peak)));
    assert.equal(z.indexOf(peak),+r.action);
    return {p:(w[2]+w[7]+w[12])/sum(w,x=>x),gap:peak-zero};
}
function commonPrefix(name,parent,trial){
    const dir=path.join(evidence,'pond-flexible-tail-straight-credit-v1');
    const observations=path.join(dir,'observations',name+'-observations.csv');
    assert.equal(hash(observations),json(path.join(dir,'context.json')).observation_hashes[name]);
    const obs=csv(observations);
    const a=parent.filter(v=>v.event==='decision'),b=trial.filter(v=>v.event==='decision');
    const rows=[];
    for(let i=0;i<Math.min(a.length,b.length);i++){
        assert.equal(a[i].control,obs[i].control);
        for(const key of ['control','x_m','y_m','z_m','rolling_speed_mm_s','unique_cells'])assert.equal(a[i][key],b[i][key]);
        rows.push({ahead:newer(obs[i]),prior:probabilities(a[i]),next:probabilities(b[i])});
        if(a[i].action!==b[i].action)break;
    }
    return rows;
}
function compareScores(rows){
    const summarize=k=>({mean_p:mean(rows,r=>r[k].p),mean_gap:mean(rows,r=>r[k].gap),
        grew:count(rows,r=>r[k].p>r.prior.p)});
    const prior=summarize('prior'),next=summarize('next');
    return {n:rows.length,prior_mean_p:prior.mean_p,next_mean_p:next.mean_p,
        increased:next.grew,prior_mean_gap:prior.mean_gap,next_mean_gap:next.mean_gap};
}
export function review(){
    const result=json(path.join(data,'result.json'));
    const {history,batches,scores,hashes,steps,selected}=result;
    assert.equal(history.length,7);
    assert(steps<=16&&steps>0&&batches.length===Math.ceil(steps/4));
    assert.equal(selected,scores.filter(v=>v.retained&&v.step).at(-1)?.step??null);
    for(const pin of json(path.join(data,'bindings.json')).pins)
        assert.equal(historicalInputHash(pin.file,pin.sha256),pin.sha256,pin.file);
    for(const {file,sha256} of hashes)assert.equal(hash(path.join(training,file)),sha256,file);
    const baseline=readCheckpoint(data,0);
    for(let i=1;i<=steps;i++){
        const current=readCheckpoint(data,i);
        assert.equal(current.actor,scores[i].fixed.actor);
        compareFrozen(baseline,current);
    }
    let previous,initial;
    const waves=[...history,...batches].map((v,i)=>{
        const stage=i<7?'history-'+(i+1):'batch-'+(i-6);
        const {lanes,summary}=waveSummary(path.join(training,stage),144+24*i,previous);
        previous=lanes;initial??=lanes;
        assert.equal(v.ahead,summary.ahead);assert.equal(v.over_2min,summary.at_least_120s);
        return {stage,...summary};
    });
    const old=path.join(evidence,'pond-flexible-tail-straight-credit-v1/data/training');
    const current=readBatches(training,batches.length);
    for(const [i,rows] of current.entries()){
        assert.equal(rows.length,24576);
        assert.equal(count(rows,newer),waves[7+i].ahead);
        assert.equal(count(rows,r=>+r.truncated!==0),0);
        assert.equal(count(rows,r=>+r.done===1),waves[7+i].terminals);
        for(const [k,r] of rows.entries()){
            assert.equal(+r.lane+1024*(+r.t),k);
            assert.equal(+r.depth,[80,75,72][Math.floor(+r.lane/2)%3]);
        }
    }
    const report={selected,steps,elapsed_s:result.elapsed_s,history_decisions:history.length*24576,
        ppo_decisions:batches.length*24576,history_s:sum(history,r=>+r.collection_s),
        ppo_collection_s:sum(batches,r=>+r.collection_s),assessment_s:sum(scores,r=>r.assessment_s),
        inherited_ended:count(initial,r=>+r.before_ended===1),
        same_swimmer_throughout:count(previous,(v,i)=>v.after_generation===initial[i].before_generation&&v.after_ended==='0'),
        waves,short_history:pooled(readBatches(old,batches.length).flat()),long_history:pooled(current.flat()),
        notes:['Samples from the seven initial collections are excluded from PPO.',
            'Ahead means higher novelty than both side probes at 80 or 240 mm. Distant sectors are counted separately.',
            'Age excludes warmup. Failed episodes can restart only during practice.',
            'The initial normalized-advantage contribution to the straight bias excludes entropy, clipping on later passes, and Adam. Standard errors group all observations by lane. Different sampled states preclude a causal comparison.']};
    if(selected){
        const comparison=json(path.join(root,'comparison.json'));
        assert.equal(comparison.step,selected);
        const receipt=json(path.join(root,'continuous.receipt.json'));
        assert.equal(receipt.inputs[3].sha256,scores[selected].fixed.actor);
        const trials=csv(path.join(root,'continuous','cases.csv'));
        const parent=path.join(evidence,'pond-flexible-tail-pond-map-v1/split');
        const previousCases=csv(path.join(parent,'cases.csv'));
        assert.deepEqual(trials.map(v=>v.case),previousCases.map(v=>v.case));
        const floors=[185,195,218,201];
        const matched=[];
        report.checks={development:scores[selected].eligible,all_half_hours:trials.every(continuousPass),
            zero_resets:comparison.overview.resets===0,mean_coverage:mean(trials,r=>+r.unique_cells/345),
            per_start:trials.map((r,i)=>{
                const name=path.join('traces',r.case+'.csv');
                const a=csv(path.join(parent,name)),b=csv(path.join(root,'continuous',name));
                assert.deepEqual(a[0],b[0]);
                const keys=Object.keys(a[0]).filter(k=>!k.startsWith('logit'));
                const match=a.length===b.length&&a.every((v,j)=>keys.every(key=>v[key]===b[j][key]));
                matched.push(...commonPrefix(r.case,a,b));
                const decisions=b.filter(v=>v.event==='decision');
                return {case:r.case,finished:continuousPass(r),identical_path_and_actions:match,
                    cells:+r.unique_cells,previous:+previousCases[i].unique_cells,floor:floors[i],floor_pass:+r.unique_cells>=floors[i],
                    straight:count(decisions,straight),decisions:decisions.length,stall_s:+r.max_stall_controls/50};
            })};
        report.checks.mean_pass=report.checks.mean_coverage>=.579;
        report.matched_prefix={all:compareScores(matched),ahead:compareScores(matched.filter(x=>x.ahead))};
    }
    return report;
}
if(process.argv[1]&&import.meta.url===pathToFileURL(process.argv[1]).href)console.log(JSON.stringify(review(),null,2));

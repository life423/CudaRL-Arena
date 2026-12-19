import assert from 'node:assert/strict';
import {execFile} from 'node:child_process';
import {mkdirSync,readdirSync,readFileSync,writeFileSync} from 'node:fs';
import path from 'node:path';
import {promisify} from 'node:util';
import {repo,gait,motor,hash} from '../pond-flexible-tail-qualification/shore-boundary-run.mjs';
import {csv} from '../pond-flexible-tail-qualification/publication.mjs';

const execute=promisify(execFile),assets=path.join(repo,'assets/research-evidence');
const version=process.argv[2]??'v2';
assert(['v2','v3'].includes(version));
const rescore=process.argv[3]==='--score-only';
const snapshots=path.join(repo,'build/flexible-tail/local-bed-v2');
const build=path.join(repo,'build/flexible-tail/local-bed-'+version),exe=path.join(build,'native/Release/local_release_check.exe');
const out=path.join(assets,'pond-flexible-tail-local-bed-'+version,'release');
if(!rescore)mkdirSync(out);
const archives=JSON.parse(readFileSync(path.join(assets,'pond-flexible-tail-shore-root-cause-v1/clearance/held-worlds.json')));
const relative=f=>path.relative(repo,f).replaceAll('\\','/');
const groups=[];
for(const mm of [72,75,80])for(const seed of [2956795942,745152550]){
    const key='candidate-'+mm+'-unseen-'+seed;
    const dir=path.join(snapshots,'replays',key,'states'),files=readdirSync(dir);
    const contexts=[];
    for(const side of ['cw','ccw'])for(const control of [160,400]){
        const matches=files.filter(f=>f.startsWith('approach_'+side+'-c'+control+'-'));
        assert.equal(matches.length,1);
        contexts.push(relative(path.join(dir,matches[0])));
    }
    const late=archives.filter(f=>f.suite==='unseen'&&f.archive.includes('/candidate-'+seed+'-'+mm+'/'));
    const tick=f=>Number(/-c(\d+)-/.exec(f.archive)[1]);
    const last=late.sort((a,b)=>tick(b)-tick(a))[0];
    assert.equal(hash(path.join(repo,last.archive)),last.sha256);
    contexts.push(last.archive);
    groups.push({key,contexts:contexts.map(f=>({path:f,sha256:hash(path.join(repo,f))}))});
}
const inputs={groups,exe:hash(exe),motor:hash(motor),gait:hash(gait),
    controls:[160,400],historical:'latest archived candidate decision per depth and seed',timeout_per_batch_s:100};
if(rescore)assert.deepEqual(inputs,JSON.parse(readFileSync(path.join(out,'inputs.json'))));
else writeFileSync(path.join(out,'inputs.json'),JSON.stringify(inputs,null,2));
function mean(v){return v.reduce((a,b)=>a+b,0)/v.length;}
function median(v){const s=[...v].sort((a,b)=>a-b),i=Math.floor(s.length/2);return (s[i]+s[(s.length-1)>>1])/2;}
function score(rows){
    const completed=rows.filter(r=>r.guard==='0'),stopped=rows.filter(r=>r.guard==='2');
    const error=k=>completed.map(r=>+r[k]);
    const summary={rows:rows.length,completed:completed.length,stopped:stopped.length};
    for(const source of ['published_held','local_held','local_pulse']){
        const k=source+'_mm';
        // Only a full continuation has a full-horizon physical interval.
        // The physical query returns -1 metre outside its certified wet domain.
        // That sentinel predicts a stop but carries no metric distance.
        const metric=completed.filter(r=>source==='published_held'||r[k]>-999.99);
        const distance=metric.map(r=>Math.max(0,+r.observed_lower_mm-r[k],r[k]-r.observed_upper_mm));
        summary[source]={predicted_stop_on_completed:completed.filter(r=>r[k]<=0).length,
            positive_prediction_on_guard:stopped.filter(r=>r[k]>0).length,metric_completed:metric.length,
            mean_distance_to_physical_interval_mm:mean(distance)};
    }
    for(const source of ['held','pulse']){
        const v=error(source+'_endpoint_error_mm');
        summary[source+'_error_mm']={mean:mean(v),median:median(v)};
    }
    return summary;
}
const rows=[];
const start=performance.now();
for(const g of groups){
    const file=path.join(out,g.key+'.csv');
    if(!rescore)await execute(exe,[relative(gait),relative(motor),relative(file),...g.contexts.map(f=>f.path)],{cwd:repo,timeout:100_000,windowsHide:true});
    const batch=csv(file);assert.equal(batch.length,g.contexts.length*30);
    for(const r of batch){
        assert(['0','2'].includes(r.guard));
        if(r.guard==='0')assert.equal(+r.accepted,19200);
        assert(+r.observed_lower_mm<=+r.observed_upper_mm+.001);
    }
    rows.push(...batch);
}
const groupsByTime={all:rows,early:rows.filter(r=>r.state.startsWith('build/')),late:rows.filter(r=>r.state.startsWith('assets/'))};
const elapsed=rescore?JSON.parse(readFileSync(path.join(out,'summary.json'))).elapsed_s:(performance.now()-start)/1000;
const result={elapsed_s:elapsed,states:groups.length*5,
    physical_forks:groups.length*5*27,zero_rate_reused:groups.length*5*3,optimizer_updates:0};
for(const [group,data] of Object.entries(groupsByTime)){
    result[group]=Object.fromEntries(['held','pulse'].map(label=>[label,score(data.filter(r=>r.continuation===label))]));
}
writeFileSync(path.join(out,'summary.json'),JSON.stringify(result,null,2)+'\n');
console.log(JSON.stringify(result.all,null,2));

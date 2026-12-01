import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { copyFileSync, constants, existsSync, mkdirSync, readdirSync } from 'node:fs';
import path from 'node:path';
import { repo, parent, hash } from './shore-boundary-run.mjs';
import { csv } from './publication.mjs';

process.env.CUDARL_CHOOSER_STUDY='dual-forecast-v1';
const { archive,study,native,actorAt,read,save }=await import('./maneuver-selection.mjs');
const old=path.join(archive,'../pond-flexible-tail-local-bed-v3');
const release=path.join(old,'release');
const states=read(path.join(release,'archived-states.json'));
const predicted=csv(path.join(archive,'forecast.csv'));
const source=new Map(states.map(r=>[r.source,r.archive]));
const key=(file,action)=>file+'@'+action;
const forecasts=new Map(predicted.map(r=>[key(r.state,r.action),r]));
assert.equal(forecasts.size,450);
const calibration={};
const outcomes=new Map();
for(const name of readdirSync(release).filter(n=>/^candidate-.*\.csv$/.test(n))){
    for(const r of csv(path.join(release,name))){
        const name=r.continuation;
        const f=forecasts.get(key(source.get(r.state),r.action));
        const branchKey=key(source.get(r.state),r.action);
        if(!outcomes.has(branchKey))outcomes.set(branchKey,{});
        outcomes.get(branchKey)[name]=+r.guard===0;
        const prediction=+f[name+'_mm'];
        assert(Number.isFinite(prediction));
        if(+r.action%5===2)assert.equal(+f.held_mm,+f.pulse_mm);
        const c=calibration[name]??={completed:0,stopped:0,negative_for_completed:0,positive_for_stop:0,interval_error_sum_mm:0};
        if(+r.guard===0){
            c.completed++;c.negative_for_completed+=Number(prediction<=0);
            c.interval_error_sum_mm+=Math.max(0,+r.observed_lower_mm-prediction,prediction-(+r.observed_upper_mm));
        }else {assert.equal(+r.guard,2);c.stopped++;c.positive_for_stop+=Number(prediction>0);}
    }
}
const discriminated={only_held:{observed:0,both_signs_correct:0},only_release:{observed:0,both_signs_correct:0}};
for(const [k,r] of outcomes){
    assert.equal(typeof r.pulse,'boolean');assert.equal(typeof r.held,'boolean');
    if(r.pulse===r.held)continue;
    const f=forecasts.get(k),d=r.held?discriminated.only_held:discriminated.only_release;
    ++d.observed;
    d.both_signs_correct+=Number((+f.held_mm>0)===r.held && (+f.pulse_mm>0)===r.pulse);
}
for(const c of Object.values(calibration)){
    assert.equal(c.stopped+c.completed,450);
    c.mean_error_outside_certified_interval_mm=c.interval_error_sum_mm/c.completed;
    delete c.interval_error_sum_mm;
}
const selected=read(path.join(study,'selection/selected.json'));
const final=read(path.join(study,'qualification/decision.json'));
assert.equal(selected.update,final.update);
const short=read(path.join(study,'selection/short-scores.json'));
const last=short.at(-1).update;
const audit=path.join(study,'native/Release/dual_forecast_audit.exe');
const candidate=actorAt(selected.update??last);
const output=path.join(archive,'candidate-policy.csv');
execFileSync(audit,['policy',output,candidate,...states.map(s=>s.archive)],{cwd:repo,windowsHide:true,timeout:15000});
const oldPolicy=csv(path.join(archive,'parent-policy.csv'));
const newPolicy=csv(output);
function switches(rows){
    const counts={continued_turn:0,reversed:0,straightened:0,started_turn:0,continued_straight:0};
    for(const r of rows){
        const side=a=>Math.sign((+a)%5-2);
        const a=side(r.previous),b=side(r.decision);
        const category=a===0?(b===0?'continued_straight':'started_turn'):b===0?'straightened':a===b?'continued_turn':'reversed';
        counts[category]++;
    }
    return counts;
}
assert.deepEqual(oldPolicy.map(r=>r.state),newPolicy.map(r=>r.state));
const liveChoices=[],nearChoices=[],shoreWindows=[];
if(final.fixed){
    for(const mm of [72,75,80]){
        const dir=path.join(study,'qualification/candidate/shore-'+mm+'/assessment/traces');
        const names=readdirSync(dir).filter(f=>f.endsWith('.csv'));assert.equal(names.length,8);
        for(const name of names){
            const trace=csv(path.join(dir,name));
            const steps=trace.filter(r=>r.event==='decision');
            let run=0,longest=0,lastControl=0;
            for(const r of trace.filter(x=>x.event==='macro')){
                const ticks=(+r.control)-lastControl;assert.equal(ticks,4);
                run=+r.clearance_bound_mm>0 && +r.clearance_bound_mm<=20?run+ticks:0;
                longest=Math.max(longest,run);lastControl=+r.control;
            }
            shoreWindows.push({mm,swimmer:name.slice(0,-4),start_gap_mm:+trace[0].clearance_bound_mm,longest_s:longest*.02});
            for(let i=1;i<steps.length;++i){
                const r=steps[i],pair={previous:steps[i-1].action,decision:r.action};
                assert(r.action!=='' && Number.isInteger(+r.action) && +r.action>=0 && +r.action<15);
                liveChoices.push(pair);
                if(+r.clearance_bound_mm>0 && +r.clearance_bound_mm<=20)nearChoices.push(pair);
            }
        }
    }
}
const data=path.join(archive,'data');
const copy=(from,to)=>{
    mkdirSync(path.dirname(to),{recursive:true});copyFileSync(from,to,constants.COPYFILE_EXCL);
    assert.equal(hash(from),hash(to));
};
for(const name of ['parent-import.json','input-expansion.json','maneuver-inputs.json','distant-senses.json','moving-geometry.json'])
    copy(path.join(study,'preflight',name),path.join(data,'preflight',name));
const equivalence=path.join(study,'equivalence-final/verification.json');
assert.equal(read(equivalence).identical,24);
copy(equivalence,path.join(data,'preflight/native-equivalence.json'));
for(const r of short){
    const block='block-'+r.update;
    for(const n of ['updates.csv','maneuver-rewards.csv','regions.csv','result.json','receipt.json','score.json'])
        copy(path.join(study,block,n),path.join(data,block,n));
    copy(actorAt(r.update),path.join(data,block,'actor.bin'));
}
copy(path.join(study,'block-'+last,'latest.checkpoint'),path.join(data,'final-session.bin'));
if(selected.update!==null && selected.update!==last)
    copy(path.join(study,'block-'+selected.update,'latest.checkpoint'),path.join(data,'selected-session.bin'));
for(const name of ['candidate-bindings.json','short-scores.json','long-scores.json','parent-screen.json','parent-long.json','selected.json']){
    const f=path.join(study,'selection',name);
    if(existsSync(f))copy(f,path.join(data,'selection',name));
}
function keepResults(root,dest){
    for(const entry of readdirSync(root,{withFileTypes:true})){
        const file=path.join(root,entry.name),to=path.join(dest,entry.name);
        if(entry.isDirectory()){if(entry.name!=='traces')keepResults(file,to);}
        else if(/^(cases\.csv|starts\.csv|summary\.json|decision\.json|bindings\.json|receipt\.json|result\.json)$/.test(entry.name)||entry.name.endsWith('.receipt.json'))copy(file,to);
    }
}
keepResults(path.join(study,'qualification'),path.join(data,'qualification'));
for(const stage of ['screen','long']){
    const dir=path.join(study,'selection',stage);
    if(existsSync(dir))keepResults(dir,path.join(data,'selection',stage));
}
const decisions=read(path.join(study,'training/result.json'));
const timing={process_wall_s:0,rollout_physics_s:0,gpu_inference_s:0,gpu_ppo_s:0};
for(const r of short){
    const root=path.join(study,'block-'+r.update);
    const block=read(path.join(root,'result.json'));
    timing.process_wall_s+=read(path.join(root,'receipt.json')).wall_s;
    timing.rollout_physics_s+=block.gpu_physics_ms/1000;
    timing.gpu_inference_s+=block.gpu_inference_ms/1000;
    timing.gpu_ppo_s+=block.gpu_ppo_ms/1000;
}
const depth=Object.fromEntries([72,75,80].map(mm=>[mm,{samples:0,first_spawn:0,respawn:0,valid:0}]));
for(const r of short)for(const m of csv(path.join(study,'block-'+r.update,'maneuver-rewards.csv'))){
    const d=depth[m.depth_mm];d.samples+=+m.decisions;d.first_spawn+=+m.first_spawn;d.respawn+=+m.later_spawn;d.valid+=+m.valid_forecast_pairs;
    assert.equal(+m.total_cost,0);
}
for(const d of decisions.depth_samples){assert.equal(d.transitions,depth[d.mm].samples);assert.equal(d.transitions,depth[d.mm].first_spawn+depth[d.mm].respawn);}
const protectedFiles=read(path.join(archive,'../pond-flexible-tail-maneuver-room-v1/protected-inputs.json'));
for(const b of protectedFiles)assert.equal(hash(path.join(repo,b.path)),b.sha256);
const geometry=csv(path.join(archive,'proof.csv'));
assert.equal(geometry.length,4);
for(const r of geometry){assert.equal(+r.link,0);assert.equal(+r.reason,4);assert.equal(+r.visits,8192);assert.equal(+r.extended_reason,0);assert(+r.extended_lower_mm>0);}
save(path.join(archive,'results.json'),{selected,last,decisions,depth,timing,shoreWindows,calibration,discriminated,geometry,final,protected_files_verified:protectedFiles.length,
    trainer_sha256:hash(path.join(study,'native/Release/pond_flexible_tail_rate_chooser.exe')),evaluator_sha256:hash(native),audit_sha256:hash(audit),
    fixed_decisions:final.fixed?{successive_decisions:liveChoices.length,all:switches(liveChoices),in_near_band:nearChoices.length,near:switches(nearChoices)}:null,
    policy_diagnostic:{checkpoint:selected.update??last,candidate_sha256:hash(candidate),parent_sha256:hash(parent),states:newPolicy.length,
        changed_actions:newPolicy.filter((r,i)=>r.decision!==oldPolicy[i].decision).length,
        changed_by_zeroing_forecasts:newPolicy.filter(r=>r.decision!==r.without_forecasts).length,
        parent:switches(oldPolicy),candidate:switches(newPolicy)}});

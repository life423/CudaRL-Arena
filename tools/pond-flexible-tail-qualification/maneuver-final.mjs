import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {execFile} from 'node:child_process';
import {promisify} from 'node:util';
import {cpSync,mkdirSync} from 'node:fs';
import path from 'node:path';
import {study,archive,native,depths,actorAt,save,read,dual} from './maneuver-selection.mjs';
import {repo,parent,gait,motor,fixture,evidence,hash,evaluate as run} from './shore-boundary-run.mjs';
import {csv,assessment,maximumShoreArc,stallPass,continuousPass} from './publication.mjs';
import {startHashes,seedPass,passesHours,confirmReceipt} from './shore-boundary-publication.mjs';
import {scoreOriginalMoving,movingPublication} from './moving-publication.mjs';

const execute=promisify(execFile);
const selection=path.join(study,'selection/selected.json'),q=path.join(study,'qualification');
const candidate=path.join(q,'candidate'),reference=path.join(evidence,'qualification/candidate');
const oldSeed=path.join(repo,'assets/research-evidence/pond-flexible-tail-shore-boundary-v1/evaluation/qualification');
const seeds=[0xB03D2026,0x2C6A2026],floors=[185,195,218,201];
const fixtures=path.join(evidence,'qualification/fixtures');
function localBedParent(mm,suite){
    const root=path.join(repo,'assets/research-evidence/pond-flexible-tail-local-bed-v3/replays','parent-'+mm+'-'+suite);
    const receipt=read(path.join(root,'receipt.json'));
    assert.equal(receipt.actor,hash(parent));assert.equal(receipt.fixture_sha256,hash(fixture(mm)));
    const cases=path.join(root,'cases.csv');
    assert.equal(receipt.cases_sha256,hash(cases));
    return {root,rows:csv(cases)};
}
async function ps(script,args) {
    await execute('pwsh',['-NoProfile','-File',path.join(repo,'tools/pond-flexible-tail-qualification',script),...args],
        {cwd:repo,windowsHide:true,timeout:320000,maxBuffer:4096000});
}
export async function finalize(){
    const selected=read(selection);
    mkdirSync(q);
    if(dual){
        for(const b of read(path.join(study,'selection/candidate-bindings.json')))
            assert.equal(hash(path.resolve(repo,b.path)),b.sha256,b.path);
    }else{
        const rules=read(path.join(study,'final-rule-binding.json'));
        assert.equal(rules.sha256,hash(path.join(archive,'final-gates.md')));
        const enduranceRule=read(path.join(study,'endurance-rule-binding.json'));
        assert.equal(enduranceRule.sha256,hash(path.join(archive,'endurance-gate.md')));
    }
    const report={update:selected.update,actor_sha256:selected.actor_sha256,
        fixed:null,unseen:null,original_moving:null,navigation:null,continuous:null,hours:null,
        installed:false,eligible_for_native_playback:false,failures:[]};
    const check=(ok,reason)=>{if(!ok)report.failures.push(reason);};
    const finish=()=>{save(path.join(q,'decision.json'),report);console.log(JSON.stringify(report,null,2));};
    if(selected.update===null){check(false,selected.reason);finish();return;}
    const actor=actorAt(selected.update),actorHash=hash(actor);
    assert.equal(actorHash,selected.actor_sha256);
    const [boundEval]=read(path.join(study,'selection/candidate-bindings.json'));
    assert.equal(hash(native),boundEval.sha256);
    const args=['-Evaluator',native,'-Actor',actor,'-Fixtures',fixtures,'-Output',candidate];
    const stage=name=>ps('assess.ps1',[...args,'-Stage',name]);
    await stage('shore');
    let fixedPass=0;
    const fixed=[];
    for(const mm of depths) {
        const name='shore-'+mm;
        const result=assessment(candidate,name,actorHash,hash(fixture(mm)));
        const baseline=dual?localBedParent(mm,'fixed'):assessment(reference,name,hash(parent),hash(fixture(mm)));
        assert.equal(hash(path.join(result.root,'starts.csv')),hash(path.join(baseline.root,'starts.csv')));
        assert.deepEqual(result.rows.map(r=>r.case),baseline.rows.map(r=>r.case));assert.equal(result.rows.length,8);
        check(result.summary.resets===0,mm+' mm fixed bank reset');
        const passed=r=>r.pass==='1' && r.fault==='0' && +r.accepted_substeps===144000 &&
            +r.attempted_substeps===144000 && +r.min_clearance_mm>0 && stallPass(r);
        const finishes=result.rows.filter(passed).length;
        fixedPass+=finishes;
        for(const r of result.rows) check(passed(r),mm+' mm '+r.case+' failed at '+r.simulated_s+' s (fault '+r.fault+', stall '+r.max_stall_controls+' controls).');
        const sustained=result.rows.filter(r=>passed(r)&& +r.close_time_s>=15).length;
        if(process.env.CUDARL_CHOOSER_STUDY==='shore-practice-v1'){
            const moving=result.rows.filter(r=>{
                if(!passed(r))return false;
                let last=0,consecutive=0;
                for(const step of csv(path.join(result.root,'traces',r.case+'.csv')).filter(s=>s.event==='macro')){
                    const ticks=+step.control-last;assert.equal(ticks,4);last=+step.control;
                    consecutive=+step.clearance_bound_mm>0 && +step.clearance_bound_mm<=20 &&
                        +step.rolling_speed_mm_s>=6?consecutive+ticks:0;
                    if(consecutive>=750)return true;
                }
                return false;
            }).length;
            check(moving>=4,mm+' mm has '+moving+'/8 swimmers with 15 continuous moving seconds near shore; four required.');
        }
        const mean=result.rows.reduce((n,r)=>n+(+r.close_time_s),0)/8;
        check(sustained>=4,mm+' mm has '+sustained+'/8 safe sustained shore swims; four required.');
        check(mean>=10.96,mm+' mm mean close time '+mean.toFixed(3)+' s is below 10.96 s.');
        const arc=mm===80?maximumShoreArc(path.join(result.root,'traces'),result.rows):null;
        if(mm===80)check(arc>=11.81,'80 mm arc '+arc.toFixed(3)+' degrees is below 11.81.');
        fixed.push({mm,finishes,parent:baseline.rows.filter(passed).length,sustained,mean_close_s:mean,arc_deg:arc});
    }
    const fixedRequired=dual?24:19,unseenRequired=dual?34:29;
    report.fixed={passes:fixedPass,total:24,by_depth:fixed,research_pass:fixedPass>=fixedRequired};
    check(fixedPass>=fixedRequired,'Fixed-shore requirement '+fixedRequired+'/24, scored '+fixedPass+'.');
    const seeded=[];
    for(const [i,seed] of seeds.entries()) {
        const groups=await Promise.all(depths.map(async(mm,j)=>{
            const suffix='seed-'+seed+'/candidate/depth-'+mm;
            const out=path.join(q,suffix);
            const baseline=path.join(oldSeed,'seed-'+seed,'parent-128','depth-'+mm);
            const receipt=await run(actor,mm,out,'--seeded-bank',seed,100,native);
            const bound=[hash(native),hash(gait),hash(motor),actorHash,hash(fixture(mm))];
            confirmReceipt(receipt,bound,actorHash,'--seeded-bank',seed,'qualification/'+suffix);
            const old=read(baseline+'.receipt.json');
            assert.equal(old.code,0);assert.equal(old.timeout,false);assert.equal(old.inputs[3].hash,hash(parent));
            for(const k of [1,2,4])assert.equal(old.inputs[k].hash,bound[k]);
            assert.deepEqual(old.args.slice(5),receipt.args.slice(5));
            const starts=csv(path.join(out,'starts.csv'));
            assert.equal(createHash('sha256').update(JSON.stringify(starts)).digest('hex'),startHashes[i][j]);
            assert.deepEqual(starts,csv(path.join(baseline,'starts.csv')));
            const matched=dual?localBedParent(mm,'unseen-'+seed):null;
            if(matched)assert.deepEqual(starts,csv(path.join(matched.root,'starts.csv')));
            const candidateRows=csv(path.join(out,'cases.csv')),parentRows=matched?.rows??csv(path.join(baseline,'cases.csv'));
            const names=starts.map(r=>r.case);
            assert.equal(names.length,6);
            for(const table of [candidateRows,parentRows]) {
                assert.deepEqual(table.map(r=>r.case),names);
                assert(table.every(r=>+r.depth_mm===mm && +r.seed===seed));
            }
            return candidateRows.map((row,k)=>({row,parent:parentRows[k]}));
        }));
        seeded.push(...groups.flat());
    }
    const exit=r=>seedPass(r) && +r.first_exit_s>=0;
    const passes=seeded.filter(({row:r})=>seedPass(r)).length;
    report.unseen={passes,total:36,parent:seeded.filter(({parent:r})=>seedPass(r)).length,by_depth:depths.map(mm=>{
        const cases=seeded.filter(({row:r})=>+r.depth_mm===mm);
        return {mm,ccw:cases.filter(({row:r})=>r.case.endsWith('_ccw')&&seedPass(r)).length,
            cw:cases.filter(({row:r})=>r.case.endsWith('_cw')&&seedPass(r)).length};
    })};
    check(passes>=unseenRequired,'Unseen bank approaches '+passes+'/36, '+unseenRequired+' required.');
    for(const {row:r,parent:p} of seeded){
        const label=[r.seed,r.depth_mm,r.case].join('/');
        check(!seedPass(p)||seedPass(r),'Lost reserved finish '+label);
        if(r.suite!=='approach')check(!exit(p)||exit(r),'Lost reserved exit '+label);
    }
    for(const mm of depths)for(const side of ['cw','ccw'])
        check(seeded.some(({row:r})=>+r.depth_mm===mm&&r.case==='parallel_'+side&&exit(r)),
            mm+' mm has no safe open-water exit after parallel_'+side+'.');
    if(fixedPass<fixedRequired || passes<unseenRequired || (dual && report.failures.length)){finish();return;}
    if(!report.failures.length){
        await ps('original-moving-final.ps1',['-Evaluator',native,'-Actor',actor,'-Output',candidate]);
        const moving=depths.flatMap(mm=>scoreOriginalMoving(csv(path.join(candidate,'original-moving-'+mm,'assessment/cases.csv')),mm));
        report.original_moving=moving.filter(r=>r.passed).length;
        for(const r of moving)check(r.passed,'Lost original moving case '+r.depth_mm+'/'+r.case);
    }
    if(!report.failures.length){
        await stage('navigation');
        const nav=assessment(candidate,'navigation',actorHash,hash(fixture(80)));
        report.navigation={short:nav.summary.diagnostic_passes,five_minute:nav.summary.endurance_passes};
        check(nav.summary.pass && nav.summary.resets===0 && nav.summary.diagnostic_passes===12 &&
            nav.summary.endurance_passes===4 && nav.rows.every(r=>r.pass==='1'&&stallPass(r)),'Original navigation failed.');
    }

    if(dual && report.failures.length){finish();return;}
    await stage('continuous');
    if(!report.failures.length){
        cpSync(path.join(evidence,'qualification/installed'),path.join(q,'installed'),{recursive:true,errorOnExist:true});
        const full=movingPublication(q,actor,selection);
        report.failures.push(...full.failures);
    }
    const long=assessment(candidate,'continuous',actorHash,hash(fixture(80)));
    assert.equal(long.rows.length,4);assert.equal(long.summary.reference_cells,345);
    assert.deepEqual(long.rows.map(r=>r.case),['endurance_godot_rest','endurance_northeast','endurance_west','endurance_southwest']);
    check(long.summary.resets===0 && long.summary.faults===0,'Long swims recorded a reset or fault.');
    for(const [i,r] of long.rows.entries()){
        check(continuousPass(r),r.case+' failed its 30-minute physical or individual stall gate.');
        check(+r.unique_cells>=floors[i],r.case+' failed its '+floors[i]+' cell coverage floor.');
    }
    const cells=long.rows.reduce((n,r)=>n+(+r.unique_cells),0);
    const researchPass=long.summary.resets===0 && long.summary.faults===0 && cells>=800 &&
        long.rows.every((r,i)=>continuousPass(r) && +r.unique_cells>=floors[i]);
    report.continuous={passes:long.rows.filter(continuousPass).length,cells,coverage_percent:100*cells/(4*345),research_pass:researchPass};
    check(cells>=800,'Coverage below the exact 57.9% threshold.');
    if(!researchPass || (dual && report.failures.length)){finish();return;}
    const output=path.join(study,'endurance/update-'+selected.update);
    await run(actor,80,output,'--extended-hours',15,300,native);
    report.hours=long.rows.map((r,i)=>({case:r.case,passes:passesHours(csv(path.join(output,r.case+'.csv')),r,floors[i])}));
    check(report.hours.every(r=>r.passes),'One or more swimmers failed the 60/120-minute progression.');
    assert.equal(hash(actor),actorHash);
    report.eligible_for_native_playback=report.failures.length===0;
    finish();
}
await finalize();

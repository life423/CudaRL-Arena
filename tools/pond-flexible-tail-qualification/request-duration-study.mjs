import assert from 'node:assert/strict';
import path from 'node:path';
import {mkdirSync,readFileSync,writeFileSync} from 'node:fs';
import {execFile} from 'node:child_process';
import {promisify} from 'node:util';
import {repo,gait,motor,hash,evaluate} from './shore-boundary-run.mjs';
import {csv,stallPass} from './publication.mjs';

const execute=promisify(execFile), read=f=>JSON.parse(readFileSync(f,'utf8'));
const archive=path.join(repo,'assets/research-evidence/pond-flexible-tail-request-duration-v1');
const root=path.join(archive,'comparison');
const prior=path.join(archive,'../pond-flexible-tail-credit-window-v1/data');
const build=path.join(repo,'build/flexible-tail/request-duration-v1/native/Release');
const trainer=path.join(build,'pond_flexible_tail_rate_chooser.exe');
const evaluator=path.join(build,'pond_flexible_tail_rate_evaluate.exe');
const starts=path.join(archive,'../pond-flexible-tail-reliable-chooser-v1/data/inputs/train-worlds.bin');
const parent=path.join(prior,'long/session.bin'),selector=path.join(prior,'long/actor.bin');
const task=csv(path.join(prior,'arms.csv')).find(r=>r.arm==='long').task;
const save=(f,x)=>writeFileSync(f,JSON.stringify(x,null,2)+'\n',{flag:'wx'});
const deployed=read(path.join(repo,'flexible-tail-preview/live_data/exploration-deployment.json'));
const protectedFiles=[...deployed.files.map(f=>[path.resolve(repo,f.path),f.sha256]),...[parent,selector,gait,motor].map(f=>[f,hash(f)])];
for(const f of read(path.join(prior,'bindings.json'))){
    if(/session-128|actor-128|selected-session|from-128/.test(f.file))
        protectedFiles.push([path.resolve(repo,f.file),f.sha256]);
}
const verify=()=>protectedFiles.forEach(([f,h])=>assert.equal(hash(f),h));
assert.equal(hash(selector),'36196D74BF458D5D3275139DA6D8D61EB0F3B20E5CCC77041FF90B52B673D909');
const safe=r=>r.pass==='1' && r.fault==='0' && +r.min_clearance_mm>0 && stallPass(r);
async function screen(arm,actor){
    const suite={};
    for(const [name,mode,seed] of [['tangent','--tangent-development',0x6c11261b],['approach','--maneuver-screen',0x6d4e126b]]){
        suite[name]=(await Promise.all([72,75,80].map(async mm=>{
            const out=path.join(root,'screen',arm,name,String(mm));
            await evaluate(actor,mm,out,mode,seed,105,evaluator);
            assert.equal(hash(path.join(out,'starts.csv')),hash(path.join(prior,'screen/long',name,String(mm),'starts.csv')));
            return csv(path.join(out,'cases.csv'));
        }))).flat();
    }
    const tangent=suite.tangent,approach=suite.approach.filter(r=>r.suite!=='interior'),interior=suite.approach.filter(r=>r.suite==='interior');
    assert.deepEqual([tangent.length,approach.length,interior.length],[12,18,6]);
    const sustained=tangent.filter(r=>safe(r)&&+r.longest_moving_near_s>=15);
    const score={arm,actor:hash(actor),request_selector:hash(selector),interior:interior.filter(safe).length,
        interior_cells:interior.reduce((n,r)=>n+Number(r.unique_cells),0),approach:approach.filter(safe).length,
        tangent_finishes:tangent.filter(safe).length,sustained:sustained.length,
        peak_s:Math.max(...tangent.map(r=>+r.longest_moving_near_s)),
        sustained_depth_direction:[...new Set(sustained.map(r=>r.depth_mm+'_'+r.case.split('_').at(-1)))]};
    score.eligible=score.interior===6&&score.approach>=17&&score.sustained_depth_direction.length===6;
    save(path.join(root,'screen',arm,'score.json'),score);return score;
}
const mode=process.argv[2];
verify();
if(mode==='train'){
    mkdirSync(root);
    save(path.join(root,'bindings.json'),[...protectedFiles.map(([file,sha256])=>({file:path.relative(repo,file),sha256})),
        ...[trainer,starts,path.join(archive,'protocol.md')].map(f=>({file:path.relative(repo,f),sha256:hash(f)}))]);
    for(const arm of ['learned','fixed']){
        const args=[arm,gait,motor,starts,parent,task,selector,path.join(root,arm)],begin=performance.now();
        try {
            const result=await execute(trainer,args,{cwd:repo,windowsHide:true,timeout:385000});
            save(path.join(root,arm+'.receipt.json'),{args,code:0,...result,wall_s:(performance.now()-begin)/1000});
        } catch(e){
            save(path.join(root,arm+'.receipt.json'),{args,code:e.code,signal:e.signal,stderr:e.stderr,stdout:e.stdout,wall_s:(performance.now()-begin)/1000});throw e;
        } finally{verify();}
    }
}else if(mode==='screen'){
    const arm=process.argv[3];
    assert(['fixed','learned'].includes(arm));
    const actor=arm==='fixed'?selector:path.join(root,arm,'chooser.duration');
    if(arm==='learned')assert.equal(hash(path.join(root,arm,'actor.bin')),hash(selector));
    console.log(await screen(arm,actor));verify();
}else if(mode==='forks'){
    const arm=process.argv[3];
    assert(['fixed','uniform','learned'].includes(arm));
    const dir=path.join(root,'forks');mkdirSync(dir,{recursive:true});
    const source=arm==='learned'?'learned':'fixed';
    const actor=arm==='fixed'?selector:path.join(root,source,'chooser.duration');
    const fixtures=[72,75,80].flatMap(mm=>['ccw','cw'].map(side=>path.join(archive,
        '../pond-flexible-tail-shore-practice-v1/release-diagnostic',String(mm),'parallel_'+side+'-fork.bin')));
    const exe=path.join(build,'duration_forks.exe'),csvFile=path.join(dir,arm+'.csv');
    const args=[gait,motor,actor,csvFile,...fixtures],begin=performance.now();
    const inputs=[exe,gait,motor,selector,actor,...fixtures].map(file=>({file:path.relative(repo,file),sha256:hash(file)}));
    const result=await execute(exe,args,{cwd:repo,windowsHide:true,timeout:65000});
    const all=csv(csvFile);assert.equal(all.length,arm==='fixed'?6:102);
    const summarize=rows=>({
        finishes:rows.filter(r=>r.fault==='0').length,total:rows.length,
        sustained:rows.filter(r=>r.fault==='0'&&+r.longest_moving_near_s>=15).length,
        slots:rows.reduce((s,r)=>s+Number(r.decisions),0),
        issued_1_2_4:['issued_0p8','issued_1p6','issued_3p2'].map(k=>rows.reduce((s,r)=>s+Number(r[k]),0)),
        peak_s:Math.max(...rows.map(r=>Number(r.longest_moving_near_s)))});
    const greedy=summarize(all.filter(r=>r.replicate==='-1'));
    const sampled=arm==='fixed'?null:summarize(all.filter(r=>r.replicate!=='-1'));
    save(path.join(dir,arm+'.json'),{args,inputs,...result,wall_s:(performance.now()-begin)/1000,greedy,sampled});
    verify();
}else if(mode==='report'){
    const arms={};
    for(const arm of ['fixed','learned']){
        const train=read(path.join(root,arm,'training.json')),score=read(path.join(root,'screen',arm,'score.json'));
        assert.equal(train.physical_ticks,24576);
        assert.equal(train.issued_1_2_4.reduce((n,v)=>n+v,0)+train.locked_ticks,train.physical_ticks);
        assert.equal(train.depth_ticks.reduce((n,v)=>n+v,0),train.physical_ticks);
        assert.equal(hash(path.join(root,arm,'actor.bin')),hash(selector));
        const byDepth=[72,75,80].map(mm=>{
            if(arm==='fixed')for(const suite of ['tangent','approach']){
                const table=path.join(suite,String(mm),'cases.csv');
                assert.equal(hash(path.join(root,'screen',arm,table)),hash(path.join(prior,'screen/long',table)));
            }
            const a=csv(path.join(root,'screen',arm,'approach',String(mm),'cases.csv'));
            const t=csv(path.join(root,'screen',arm,'tangent',String(mm),'cases.csv'));
            return {mm,interior:a.filter(r=>r.suite==='interior'&&safe(r)).length,
                approaches:a.filter(r=>r.suite!=='interior'&&safe(r)).length,
                sustained:t.filter(r=>safe(r)&&+r.longest_moving_near_s>=15).length,
                best_near_s:Math.max(...t.map(r=>+r.longest_moving_near_s)),
                failures:[...a,...t].filter(r=>!safe(r)).map(r=>({case:r.case,suite:r.suite,fault:r.fault,seconds:+r.simulated_s}))};
        });
        arms[arm]={train,score,byDepth,forks:read(path.join(root,'forks',arm+'.json')).greedy};
    }
    const result={arms,uniform_timing:read(path.join(root,'forks/uniform.json')).sampled,
        learned_sampled:read(path.join(root,'forks/learned.json')).sampled,
        eligible_for_full_qualification:arms.learned.score.eligible,installed:deployed.chooser_update,
        fixed_screen_matches_archived_36_cases:true,protected_file_hashes_verified:true};
    verify();save(path.join(root,'comparison.json'),result);
}else throw Error('Specify train, screen, forks or report');

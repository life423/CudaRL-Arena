import assert from 'node:assert/strict';
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import path from 'node:path';
import { setTimeout as sleep } from 'node:timers/promises';
import { evaluate, repo, parent, gait, motor, fixture, hash } from './shore-boundary-run.mjs';
import { csv, stallPass } from './publication.mjs';

const practice=process.env.CUDARL_CHOOSER_STUDY==='shore-practice-v1';
export const dual=practice || process.env.CUDARL_CHOOSER_STUDY==='dual-forecast-v1';
const studyName=practice?'shore-practice-v1':dual?'dual-forecast-v1':'maneuver-room-v1';
export const study=path.join(repo,'build/flexible-tail',studyName);
export const archive=path.join(repo,'assets/research-evidence/pond-flexible-tail-'+studyName);
export const native=path.join(study,dual?'native/Release/pond_flexible_tail_rate_evaluate.exe':'selection-build/Release/maneuver_eval.exe');
const depthEval=dual?native:path.join(study,'selection-build/Release/depth_eval.exe');
const selection=path.join(study,'selection'), protocol=path.join(archive,'selection-protocol.md');
export const depths=[72,75,80];
export const actorAt=u=>path.join(study,'training','actor-'+u+'.bin');
export const save=(file,data)=>writeFileSync(file,JSON.stringify(data,null,2)+'\n',{flag:'wx'});
export const read=file=>JSON.parse(readFileSync(file,'utf8').replace(/^\uFEFF/,''));
const seed=0x6D4E126B;
const safe=row=>row.pass==='1' && row.fault==='0' && +row.min_clearance_mm>0 && stallPass(row);
const rank=(rows,keys)=>rows.slice().sort((a,b)=>{
    for(const key of keys) if(a[key]!==b[key]) return b[key]-a[key];
    return a.update-b.update;
});
const shortKeys=['interior','weaker','shore','exits','interior_cells'];
const longKeys=['interior','retained_interior','weaker','shore','exits','worst_interior_ratio','interior_cells'];
function groupPath(stage,u,mm) {
    return path.join(selection,stage,u?'update-'+u:'parent-128','depth-'+mm);
}
export async function cohort(stage,u) {
    const actor=u?actorAt(u):parent;
    const groups=await Promise.all(depths.map(async mm=>{
        const out=groupPath(stage,u,mm);
        await evaluate(actor,mm,out,stage==='screen'?'--maneuver-screen':'--seeded-bank',seed,100,u?native:depthEval);
        return csv(path.join(out,'cases.csv'));
    }));
    const interiors=[],shores=[];
    for(const [i,rows] of groups.entries()) {
        const mm=depths[i],out=groupPath(stage,u,mm),reference=groupPath('screen',0,mm);
        assert.deepEqual(rows.map(r=>r.case),['approach_ccw','approach_cw','parallel_ccw','parallel_cw','inward_ccw','inward_cw','interior_rest','interior_moving']);
        assert(rows.every(r=>+r.depth_mm===mm && +r.seed===seed && (r.fault==='0'||r.fault==='2')));
        for(const file of ['starts.csv','initial-physical-states.bin'])
            assert.equal(hash(path.join(out,file)),hash(path.join(reference,file)),'Selection starts changed at '+mm+' mm: '+file);
        const baseline=csv(path.join(groupPath(stage,0,mm),'cases.csv')).slice(6);
        shores.push(...rows.slice(0,6));
        interiors.push(...rows.slice(6).map((r,j)=>({row:r,parent:baseline[j]})));
    }
    const interior=interiors.filter(({row:r})=>safe(r));
    const shore=shores.filter(safe),ccw=shore.filter(r=>r.case.endsWith('_ccw')).length,cw=shore.length-ccw;
    return {update:u,actor_sha256:hash(actor),interior:interior.length,retained_interior:interior.filter(({row:r,parent:p})=>+r.unique_cells>=+p.unique_cells).length,
        cw,ccw,weaker:Math.min(cw,ccw),shore:shore.length,exits:shore.filter(r=>r.suite!=='approach' && +r.first_exit_s>=0).length,
        worst_interior_ratio:Math.min(...interiors.map(({row:r,parent:p})=>safe(r)? +r.unique_cells/Math.max(1,+p.unique_cells):0)),
        interior_cells:interior.reduce((n,{row:r})=>n+(+r.unique_cells),0)};
}
function lockedInputs() {
    assert.equal(hash(parent),'7A16B85CDF19E98D150510F0D24713B592A2EB7DC5ADB124880B0E4EB30473A4');
    assert.equal(hash(motor),'01B74A18E83933E41734A29E9B6FB9ABDB9951DC2AB306D4F0CF4505015C561E');
    assert.equal(hash(gait),'2192D3A710EE3DE4D4BC24E32891EB6AF9D09D1F81600215927AA38A59D716C6');
}
export async function main(mode) {
    lockedInputs();
    if(mode==='equivalence'){
        const actor=process.argv[3]?path.resolve(process.argv[3]):path.join(study,'preflight/parent-actor.bin');
        const dest=path.join(study,'equivalence-final');
        await Promise.all(depths.map(async mm=>{
            const out=path.join(dest,'depth-'+mm);
            await evaluate(actor,mm,out,'--maneuver-screen',seed,100,native);
            for(const file of ['starts.csv','initial-physical-states.bin','cases.csv'])
                assert.equal(hash(path.join(out,file)),hash(path.join(groupPath('screen',0,mm),file)),file);
        }));
        save(path.join(dest,'verification.json'),{native:hash(native),actor:hash(actor),
            sensor:hash(path.join(repo,'src/rl/flexible_tail_maneuver_room.h')),depths,identical:24});
        return;
    }
    if(mode==='parent') {
        mkdirSync(selection,{recursive:true});
        const refs=[parent,motor,gait,...depths.map(fixture),depthEval,protocol];
        save(path.join(selection,'parent-bindings.json'),refs.map(file=>({path:path.relative(repo,file),sha256:hash(file)})));
        for(const stage of ['screen','long']) save(path.join(selection,'parent-'+stage+'.json'),await cohort(stage,0));
        return;
    }
    assert.equal(mode,'checkpoints');
    const screener=read(path.join(selection,'parent-bindings.json'));
    for(const binding of screener) assert.equal(hash(path.join(repo,binding.path)),binding.sha256);
    const equivalent=read(path.join(study,'equivalence-final/verification.json'));
    assert.equal(equivalent.identical,24);assert.equal(equivalent.native,hash(native));
    const bindings=[native,protocol,path.join(repo,'src/rl/flexible_tail_maneuver_room.h'),
        path.join(repo,'src/rl/flexible_tail_rate_chooser.h'),path.join(repo,'tools/pond-flexible-tail-chooser/rate-evaluate.cpp'),
        path.join(repo,'tools/pond-flexible-tail-chooser/shore-boundary-validation.h')];
    assert.equal(equivalent.sensor,hash(bindings[2]));
    save(path.join(selection,'candidate-bindings.json'),bindings.map(file=>({path:path.relative(repo,file),sha256:hash(file)})));
    const start=Date.now(),scores=[];
    for(let u=8;u<=128;u+=8) {
        while(!existsSync(actorAt(u))) {
            assert(Date.now()-start<3600000 && !existsSync(path.join(study,'training/failure.txt')),'Training ended before checkpoint '+u);
            await sleep(500);
        }
        const score=await cohort('screen',u);
        scores.push(score);
        save(path.join(selection,'screen','update-'+u,'score.json'),score);
        console.log('Screen',JSON.stringify(score));
    }
    save(path.join(selection,'short-scores.json'),scores);
    const shortlist=rank(scores.filter(r=>r.interior && r.weaker),shortKeys).slice(0,3);
    save(path.join(selection,'shortlist.json'),shortlist);
    if(!shortlist.length) {save(path.join(selection,'selected.json'),{update:null,reason:'No checkpoint passed minimum short screen'});return;}
    const ranked=[];
    for(const score of shortlist) ranked.push(await cohort('long',score.update));
    const ordered=rank(ranked,longKeys);
    save(path.join(selection,'long-scores.json'),ordered);
    const chosen=ordered[0];
    assert.equal(hash(actorAt(chosen.update)),chosen.actor_sha256);
    save(path.join(selection,'selected.json'),chosen);
    console.log('Frozen',JSON.stringify(chosen));
}
if(process.argv[1] && path.resolve(process.argv[1])===path.join(repo,'tools/pond-flexible-tail-qualification/maneuver-selection.mjs'))
    await main(process.argv[2]);

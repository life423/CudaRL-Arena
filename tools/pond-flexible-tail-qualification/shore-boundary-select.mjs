import assert from 'node:assert/strict';
import { cpSync,existsSync,mkdirSync,readFileSync,writeFileSync } from 'node:fs';
import { execFile } from 'node:child_process';
import { promisify } from 'node:util';
import path from 'node:path';
import { setTimeout as sleep } from 'node:timers/promises';
import { evaluate as run,repo,study,native,evidence,parent,fixture,motor,hash } from './shore-boundary-run.mjs';
import { csv,continuousPass,evaluate as publication } from './publication.mjs';
import { boundaryPublication,rankCandidates } from './shore-boundary-publication.mjs';

const execute=promisify(execFile);
const selectDir=path.join(study,'selection'),qualDir=path.join(study,'qualification');
const protocol=path.join(repo,'assets/research-evidence/pond-flexible-tail-shore-boundary-v1/selection-protocol.md');
const seed=0x71EA2026, finalSeeds=[0xB03D2026,0x2C6A2026], depths=[72,75,80];
const safe=r=>r.pass==='1' && r.fault==='0' && Number(r.max_stall_controls)<=407;
const exits=r=>safe(r) && +r.first_exit_s>=0;
const save=(file,object)=>writeFileSync(file,JSON.stringify(object,null,2)+'\n',{flag:'wx'});
const actorAt=u=>path.join(study,'training','actor-'+u+'.bin');
assert.equal(hash(parent),'7A16B85CDF19E98D150510F0D24713B592A2EB7DC5ADB124880B0E4EB30473A4');
assert.equal(hash(motor),'01B74A18E83933E41734A29E9B6FB9ABDB9951DC2AB306D4F0CF4505015C561E');
mkdirSync(selectDir);
const bindings=[native,protocol,parent,motor,...depths.map(fixture),
    ...['shore-boundary-validation.h','rate-evaluate.cpp'].map(p=>path.join(repo,'tools/pond-flexible-tail-chooser',p))];
save(path.join(selectDir,'bindings.json'),bindings.map(file=>({file:path.relative(repo,file),sha256:hash(file)})));
const start=Date.now();
async function waitActor(update) {
    const file=actorAt(update);
    while(!existsSync(file)) {
        if(existsSync(path.join(study,'training/failure.txt')) || existsSync(path.join(study,'training.receipt.json')) || Date.now()-start>3600000)
            throw Error('Timed out or training stopped before update '+update);
        await sleep(500);
    }
    // CUDA checkpoint writers close the file before exposing the next block.
    assert.equal(readFileSync(file).length,readFileSync(parent).length,'Incomplete chooser checkpoint');
    return file;
}
async function cohort(actor,folder,tag) {
    const results=await Promise.all(depths.map(async mm=>{
        const out=path.join(folder,'depth-'+mm);
        await run(actor,mm,out,'--seeded-bank',tag,100);
        const rows=csv(path.join(out,'cases.csv'));
        assert.equal(rows.length,tag===seed?8:6);
        assert(rows.every(r=>Number(r.depth_mm)===mm && Number(r.seed)===tag));
        return {mm,rows,startHash:hash(path.join(out,'starts.csv'))};
    }));
    return results;
}
const ranks=[];
let parentStarts=[],parentLong=[];
for(let u=0;u<=128;u+=8) {
    const actor=u===0?parent:await waitActor(u);
    const groups=await cohort(actor,path.join(selectDir,u===0?'parent-128':'update-'+u),seed);
    const rows=groups.flatMap(r=>r.rows);
    const interior=rows.filter(r=>r.suite==='interior');
    const hashes=groups.map(r=>r.startHash);
    if(!u) { parentStarts=hashes;parentLong=interior; }
    assert.deepEqual(hashes,parentStarts);
    const counts=interior.map(r=>safe(r)?+r.unique_cells:0);
    const retained=interior.filter((r,i)=>safe(r) && +r.unique_cells>=+parentLong[i].unique_cells).length;
    const shore=rows.filter(r=>r.suite!=='interior');
    ranks.push({update:u,actor_sha256:hash(actor),
        interior_finishes:interior.filter(safe).length,retained_interior:retained,shore_finishes:shore.filter(safe).length,
        safe_exits:shore.filter(r=>r.suite!=='approach' && exits(r)).length,
        worst_safe_coverage_ratio:Math.min(...counts.map((n,i)=>n/Math.max(1,+parentLong[i].unique_cells))),
        safe_interior_cells:counts.reduce((a,b)=>a+b,0)});
    console.log('Selection',JSON.stringify(ranks.at(-1)));
}
const ranked=rankCandidates(ranks);
const chosen=ranked[0],actor=actorAt(chosen.update);
assert.equal(hash(actorAt(0)),hash(parent));assert.equal(hash(actor),chosen.actor_sha256);
save(path.join(selectDir,'scores.json'),ranks);
save(path.join(selectDir,'selected.json'),chosen);
console.log('Frozen',JSON.stringify(chosen));
mkdirSync(qualDir,{recursive:true});
save(path.join(qualDir,'shore-boundary-study.json'),{study:'shore-boundary-v1',selected_sha256:chosen.actor_sha256});
const installed=path.join(qualDir,'installed');
if(!existsSync(installed)) cpSync(path.join(evidence,'qualification/installed'),installed,{recursive:true,errorOnExist:true});
const candidate=path.join(qualDir,'candidate');
async function powershell(script,args) {
    const output=await execute('pwsh',['-NoProfile','-File',path.join(repo,'tools/pond-flexible-tail-qualification',script),...args],
        {cwd:repo,windowsHide:true,timeout:320000,maxBuffer:4096000});
    console.log(output.stdout);if(output.stderr) console.error(output.stderr);
}
await powershell('assess.ps1',['-Evaluator',native,'-Actor',actor,'-Fixtures',path.join(evidence,'qualification/fixtures'),'-Output',candidate]);
const decision=publication(qualDir,actor);
save(path.join(qualDir,'publication.json'),decision);
const longRows=csv(path.join(candidate,'continuous/assessment/cases.csv'));
const floor=[185,195,218,201];
const mask=longRows.reduce((n,row,i)=>n|((continuousPass(row) && +row.unique_cells>=floor[i]?1:0)<<i),0);
if(mask) await run(actor,80,path.join(study,'endurance/update-'+chosen.update),'--extended-hours',mask,300);
await powershell('original-moving-final.ps1',['-Evaluator',native,'-Actor',actor,'-Output',candidate]);
for(const s of finalSeeds) {
    const pa=await cohort(parent,path.join(qualDir,'seed-'+s,'parent-128'),s);
    const ca=await cohort(actor,path.join(qualDir,'seed-'+s,'candidate'),s);
    assert.deepEqual(pa.map(g=>g.startHash),ca.map(g=>g.startHash));
}
assert.equal(hash(actor),chosen.actor_sha256);
const verified=boundaryPublication(qualDir,actor);
save(path.join(qualDir,'shore-boundary-summary.json'),verified);
console.log('Final qualification',JSON.stringify({candidate:chosen.update,eligible:verified.eligible_for_staging,failures:verified.failures}));

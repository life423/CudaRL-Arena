import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {existsSync,readFileSync} from 'node:fs';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {csv,continuousPass,stallPass} from './publication.mjs';
import {movingPublication} from './moving-publication.mjs';
import {hash,parent} from './shore-boundary-run.mjs';

const read=file=>JSON.parse(readFileSync(file,'utf8').replace(/^\uFEFF/,''));
const pathKey=s=>s.replaceAll('\\','/').toLowerCase();
const depths=[72,75,80],seeds=[0xB03D2026,0x2C6A2026];
const names=['approach_ccw','approach_cw','parallel_ccw','parallel_cw','inward_ccw','inward_cw'];
const floors=[185,195,218,201];
// Ordered hashes of the six native, reserved start tables after newline-independent CSV parsing.
export const startHashes=[
    ['b9e043963f97136ebb9366ca991677ae71288d52bed834460ae56854d5531663','f42078e2231b3babc5718f686f74c153c13801c0063b7553b12e843be8750a2e','57e02c7f135a4f442047b397748f52f6ea58cb95f68efb3c24fd25da4f3e77de'],
    ['763df5a05037fa3e8fd6223834980491a619aff73c72fc82adebbf2c106c5eaa','844eaec992275687bb515795ba87f74174cebd29d6499f6486d88249193d3e64','3863630b6c67cab42eb573b7fd6d407cbc89c7d53abc1da3115e4999c16fe92b']
];
const rankKeys=['interior_finishes','retained_interior','shore_finishes','safe_exits','worst_safe_coverage_ratio','safe_interior_cells'];
export const rankCandidates=rows=>rows.slice(1).sort((a,b)=>{
    for(const k of rankKeys) if(a[k]!==b[k]) return b[k]-a[k];
    return a.update-b.update;
});
export function confirmReceipt(receipt,reference,expectedActor,mode,argument,outputSuffix) {
    assert.equal(receipt.code,0);assert.equal(receipt.timeout,false);
    assert.deepEqual(receipt.args.slice(5),['0',mode,String(argument)]);
    assert(pathKey(receipt.args[4]).endsWith('/'+outputSuffix),'Unexpected evidence directory');
    assert.equal(receipt.inputs.length,5);
    for(const [i,entry] of receipt.inputs.entries()) {
        assert.equal(entry.hash,i===3?expectedActor:reference[i],'Receipt input mismatch '+i);
        if(i>0) assert(pathKey(receipt.args[i-1]).endsWith('/'+pathKey(entry.file)),'Unbound receipt argument');
    }
}
export function seedPass(r) {
    assert.match(r.pass,/^[01]$/);assert.match(r.fault,/^[02]$/);
    assert(r.min_clearance_mm!=='' && Number.isFinite(+r.min_clearance_mm));
    return r.pass==='1' && r.fault==='0' && +r.accepted_substeps===144000 && +r.attempted_substeps===144000 &&
        +r.min_clearance_mm>0 && stallPass(r);
}
const exit=r=>seedPass(r) && r.first_exit_s!=='' && +r.first_exit_s>=0;

export function passesHours(rows,baseline,floor) {
    assert(rows.length>=1 && rows.length<=3 && rows.every(r=>r.case===baseline.case),'Missing or mismatched endurance records');
    const first=rows[0];
    assert.equal(first.target_s,'1800');assert.equal(first.event,'stage');
    for(const k of ['accepted_substeps','attempted_substeps','unique_cells','max_stall_controls','min_clearance_mm','fault'])
        assert.equal(+first[k],+baseline[k],'30-minute continuation differs from frozen native case: '+k);
    const horizons=[1800,3600,7200];
    for(const [i,r] of rows.entries()) {
        const target=horizons[i];
        assert.equal(+r.target_s,target);
        assert(r.event==='stage'||r.event==='stop');
        const passed=r.event==='stage' && r.stage_pass==='1' && r.fault==='0' && +r.simulated_s===target &&
            +r.accepted_substeps===target*800 && +r.attempted_substeps===target*800 && +r.unique_cells>=floor &&
            +r.min_clearance_mm>0 && +r.mean_speed_mm_s>=6 && +r.max_depth_error_mm<=1 && +r.max_tilt_deg<=10 && stallPass(r);
        if(!passed) { assert.equal(i,rows.length-1,'Trajectory continued after a failed stage');return false; }
    }
    assert.equal(rows.length,3,'Missing the next eligible continuous stage');
    return true;
}
export function boundaryPublication(qualification,actor) {
    const root=path.dirname(qualification);
    const archive=existsSync(path.join(root,'selection-selected.json'));
    const selection=archive?path.join(root,'selection-selected.json'):path.join(root,'selection/selected.json');
    const chosen=read(selection), ranks=read(path.join(root,archive?'selection-scores.json':'selection/scores.json'));
    const marker=read(path.join(qualification,'shore-boundary-study.json'));
    assert.equal(marker.study,'shore-boundary-v1');assert.equal(marker.selected_sha256,chosen.actor_sha256);
    assert.deepEqual(ranks.map(r=>r.update),Array.from({length:17},(_,i)=>8*i));
    assert.deepEqual(rankCandidates(ranks)[0],chosen,'Candidate differs from frozen ranking');
    const core=movingPublication(qualification,actor,selection);
    const failures=[...core.failures],candidate=path.join(qualification,'candidate'),bindings=read(path.join(candidate,'bindings.json'));
    function inputHashes(mm) {
        const regular=read(path.join(candidate,'shore-'+mm,'shore-'+mm+'.receipt.json'));
        return [regular.executable,...regular.arguments.slice(0,4)].map(file=>{
            const match=bindings.filter(b=>pathKey(file).endsWith('/'+pathKey(b.path)));
            assert.equal(match.length,1);return match[0].sha256;
        });
    }
    const compare=[];
    for(const s of seeds) for(const mm of depths) {
        const pair=['parent-128','candidate'].map(role=>{
            const suffix='seed-'+s+'/'+role+'/depth-'+mm, where=path.join(qualification,suffix);
            confirmReceipt(read(where+'.receipt.json'),inputHashes(mm),role==='candidate'?hash(actor):hash(parent),
                           '--seeded-bank',s,'qualification/'+suffix);
            const starts=csv(path.join(where,'starts.csv')),rows=csv(path.join(where,'cases.csv'));
            assert.equal(createHash('sha256').update(JSON.stringify(starts)).digest('hex'),startHashes[seeds.indexOf(s)][depths.indexOf(mm)],
                         'Reserved seeded fixture changed');
            for(const table of [starts,rows]) {
                assert.deepEqual(table.map(r=>r.case),names);
                assert(table.every(r=>+r.seed===s && +r.depth_mm===mm));
            }
            assert.deepEqual(rows.map(r=>r.suite),['approach','approach','parallel','parallel','inward','inward']);
            return {rows,starts};
        });
        assert.deepEqual(pair[0].starts,pair[1].starts,'Unmatched seeded trajectories');
        for(let i=0;i<6;++i) {
            const p=pair[0].rows[i],c=pair[1].rows[i],label=[s,mm,p.case].join('/');
            if(seedPass(p) && !seedPass(c)) failures.push('Lost seeded physical finish '+label);
            if(p.suite!=='approach' && exit(p) && !exit(c)) failures.push('Lost seeded bank exit '+label);
            compare.push({parent:p,candidate:c});
        }
    }
    for(const mm of depths) for(const name of ['parallel_cw','parallel_ccw'])
        if(!compare.some(({candidate:r})=>+r.depth_mm===mm && r.case===name && exit(r)))
            failures.push(mm+' mm had no safe open-water exit after '+name+' across its two seeds.');
    const native=csv(path.join(candidate,'continuous/assessment/cases.csv'));
    const mask=native.reduce((n,r,i)=>n|((continuousPass(r) && +r.unique_cells>=floors[i]?1:0)<<i),0);
    const suffix='endurance/update-'+chosen.update,where=path.join(root,suffix),hours=[];
    let qualified=0;
    if(mask) {
        confirmReceipt(read(where+'.receipt.json'),inputHashes(80),hash(actor),'--extended-hours',mask,suffix);
        for(const [i,r] of native.entries()) if(mask & (1<<i)) {
            const stages=csv(path.join(where,r.case+'.csv'));
            qualified+=Number(passesHours(stages,r,floors[i]));hours.push(...stages);
        }
    }
    if(qualified!==4) failures.push('Two-hour passes '+qualified+'/4 from eligible 30-minute starts.');
    return {...core,chosen,seeded:compare,hours,eligible_mask:mask,eligible_for_staging:!failures.length,failures};
}
if(process.argv[1] && path.resolve(process.argv[1])===fileURLToPath(import.meta.url)) {
    const [qualification,actor,option]=process.argv.slice(2);
    assert(qualification && actor && [undefined,'--report-only'].includes(option));
    const report=boundaryPublication(path.resolve(qualification),actor);
    console.log(JSON.stringify({selected:report.chosen.update,eligible_for_staging:report.eligible_for_staging,failures:report.failures},null,2));
    if(!report.eligible_for_staging && !option) process.exitCode=1;
}

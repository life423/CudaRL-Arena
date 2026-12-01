import {test} from 'node:test';
import assert from 'node:assert/strict';
import {cpSync,mkdtempSync,readFileSync,rmSync,writeFileSync} from 'node:fs';
import {tmpdir} from 'node:os';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {boundaryPublication,passesHours} from './shore-boundary-publication.mjs';

const archive=fileURLToPath(new URL('../../assets/research-evidence/pond-flexible-tail-shore-boundary-v1/',import.meta.url));
test('a candidate needs the native results for every reserved seed and the correct frozen actor in every receipt',t=>{
    const temp=mkdtempSync(path.join(tmpdir(),'pond-shore-boundary-'));
    t.after(()=>rmSync(temp,{recursive:true,force:true}));
    cpSync(path.join(archive,'evaluation'),temp,{recursive:true});
    const qualification=path.join(temp,'qualification'),actor=path.join(archive,'training/actor-88.bin');
    const run=()=>boundaryPublication(qualification,actor);
    const report=run();
    assert.equal(report.eligible_for_staging,false);
    assert.equal(report.seeded.length,36);assert.equal(report.eligible_mask,1);
    assert(report.failures.includes('Two-hour passes 0/4 from eligible 30-minute starts.'));
    const seededReceipt=path.join(qualification,'seed-745152550/candidate/depth-75.receipt.json');
    const original=readFileSync(seededReceipt,'utf8');
    const corrupt=JSON.parse(original);
    corrupt.inputs[3].hash='0'.repeat(64);
    writeFileSync(seededReceipt,JSON.stringify(corrupt));
    assert.throws(run,/Receipt input mismatch 3/);
    writeFileSync(seededReceipt,original);
    const hourFile=path.join(temp,'endurance/update-88/endurance_godot_rest.csv');
    rmSync(hourFile);
    assert.throws(run,/ENOENT.*endurance_godot_rest\.csv/);
    rmSync(seededReceipt);
    assert.throws(run,/ENOENT.*depth-75.receipt.json/);
});
test('two-hour qualification requires all three stages, exact substeps, and the inclusive per-swimmer stall bound',()=>{
    const rows=[1800,3600,7200].map(s=>({case:'swimmer',target_s:String(s),event:'stage',stage_pass:'1',fault:'0',
        simulated_s:String(s),max_stall_controls:'407',min_clearance_mm:'2',unique_cells:'201',max_depth_error_mm:'0.8',
        max_tilt_deg:'7',mean_speed_mm_s:'7.2',accepted_substeps:String(s*800),attempted_substeps:String(s*800)}));
    assert(passesHours(rows,rows[0],201));
    assert.throws(()=>passesHours(rows.slice(0,2),rows[0],201),/Missing the next eligible/);
    assert.equal(passesHours([rows[0],rows[1],{...rows[2],max_stall_controls:'408'}],rows[0],201),false);
    assert.equal(passesHours([rows[0],rows[1],{...rows[2],accepted_substeps:'5759999'}],rows[0],201),false);
});

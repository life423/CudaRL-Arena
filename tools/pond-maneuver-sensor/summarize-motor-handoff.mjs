import assert from 'node:assert/strict';
import {readFileSync,writeFileSync,mkdirSync,copyFileSync} from 'node:fs';
import {gzipSync} from 'node:zlib';
import {createHash} from 'node:crypto';
import path from 'node:path';
const [run,out]=process.argv.slice(2);
assert(run&&out,'Usage: node summarize-motor-handoff.mjs CAPTURE_ROOT NEW_EVIDENCE');
const raw=path.join(run,'motor');
mkdirSync(out);
function rows(file){
    const [h,...lines]=readFileSync(file,'utf8').trimEnd().split(/\r?\n/).map(s=>s.split(','));
    return lines.map(r=>{assert.equal(r.length,h.length);return Object.fromEntries(h.map((k,i)=>[k,r[i]]));});
}
const t=rows(path.join(raw,'controls.csv')),cases=rows(path.join(raw,'outcomes.csv'));
const groups=rows(path.join(raw,'aligned-speed-observability.csv'));
assert.equal(cases.length,72);
assert.equal(groups.length,24);
assert(groups.every(r=>+r.max_input_delta_vs_6===0&&+r.max_output_delta_vs_6===0));
const stats=[];
const mean=(v,key)=>v.reduce((a,b)=>a+Number(b[key]),0)/v.length;
for(const c of cases){
    const v=t.filter(r=>['actor','phase','decision_control','action'].every(k=>r[k]===c[k]));
    const elapsed=+c.decision_control===40?2.4:.64;
    const common=v.filter(r=>+r.seconds<=elapsed+1e-5);
    const last=common.at(-1),start=common[0];
    if(Math.abs(+last.seconds-elapsed)>.0001) continue;
    stats.push({...Object.fromEntries(['actor','phase','decision_control','action'].map(k=>[k,c[k]])),
        elapsed_s:elapsed,requested_speed_mm_s:last.requested_speed_mm_s,requested_rate_deg_s:last.requested_rate_deg_s,
        instant_speed_mm_s:last.instant_speed_mm_s,half_s_speed_mm_s:last.half_s_speed_mm_s,beat_speed_mm_s:last.beat_speed_mm_s,
        first_amp_scale:start.next_amplitude_scale,mean_amp_scale:mean(common.slice(0,-1),'next_amplitude_scale'),
        first_phase_rate_scale:start.next_rate_phase_scale,mean_phase_rate_scale:mean(common.slice(0,-1),'next_rate_phase_scale'),
        root_swing_rad:Math.max(...common.map(r=>+r.root_yaw_rad))-Math.min(...common.map(r=>+r.root_yaw_rad)),
        beats_period_s:last.beat_period_s,period_measured:last.period_measured,
        target_deg_start:start.target_heading_deg,target_deg_end:last.target_heading_deg,
        body_deg_end:last.body_heading_deg,beat_course_deg_start:start.beat_COM_course_deg,beat_course_deg_end:last.beat_COM_course_deg,
        run_duration:c.simulated_s,run_fault:c.fault});
}
const head=Object.keys(stats[0]);
writeFileSync(path.join(out,'matched-speed-turns.csv'),[head,...stats.map(s=>head.map(k=>s[k]))].map(r=>r.join(',')).join('\n')+'\n');
copyFileSync(path.join(raw,'outcomes.csv'),path.join(out,'outcomes.csv'));
copyFileSync(path.join(raw,'aligned-speed-observability.csv'),path.join(out,'aligned-speed-observability.csv'));
copyFileSync(path.join(raw,'receipt.json'),path.join(out,'receipt.json'));
writeFileSync(path.join(out,'controls.csv.gz'),gzipSync(readFileSync(path.join(raw,'controls.csv'))));
const inputs=['flexible-tail-preview/live_data/fitted-gait.bin','flexible-tail-preview/live_data/exploration-motor-88.bin',
'src/rl/flexible_tail_rate_chooser.h','src/rl/flexible_tail_fast_steering.h','src/rl/flexible_tail_steering_policy.h',
'tools/pond-maneuver-sensor/motor-handoff.cpp','build/flexible-tail/maneuver-sensor-v1/Release/motor_handoff_audit.exe'];
for(const actor of ['parent','candidate'])for(const phase of [8,9])for(const c of [40,160])inputs.push(path.join(run,actor+'-80','phase'+phase+'-c'+c+'.bin'));
writeFileSync(path.join(out,'bindings.json'),JSON.stringify(inputs.map(file=>({file:file.replaceAll('\\','/'),
    sha256:createHash('sha256').update(readFileSync(file)).digest('hex')})),null,2)+'\n');

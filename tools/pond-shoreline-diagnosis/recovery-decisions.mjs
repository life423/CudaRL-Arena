import assert from 'node:assert/strict';
import {readFileSync,writeFileSync} from 'node:fs';
import {fileURLToPath} from 'node:url';
import path from 'node:path';
import {csv} from '../pond-flexible-tail-qualification/publication.mjs';

const evidence=fileURLToPath(new URL('../../assets/research-evidence/pond-flexible-tail-shore-root-cause-v1/',import.meta.url));
const read=name=>csv(path.join(evidence,name));
const choices=new Map(read('policy/decisions.csv').map(r=>[r.id,r]));
const motion=new Map(['fixed','unseen','stalls'].flatMap(scope=>
    read('policy/'+scope+'-motion.csv').filter(r=>r.stage==='before').map(r=>[r.id,r])));
const found=new Map();
function record(id,control,failure,atFailure,action,hold,second,gap,stall) {
    const key=id+'-c'+control,p=choices.get(key),m=motion.get(key);
    assert(p&&m,'Missing native decision '+key);
    const prior=found.get(id);
    if(prior&&prior.cue_s>=control*.02)return;
    found.set(id,{id,failure,natural_failure_s:atFailure,cue_s:control*.02,actual_mm_s:+m.instant_mm_s,
        beat_velocity_mm_s:+m.feedback_mm_s,body_heading_deg:+m.body_heading_deg,travel_deg:+m.feedback_COM_course_deg,
        course_deg_s:+m.course_rate_deg_s,curvature_rad_m:+m.curvature_rad_m,radius_mm:+m.radius_mm,
        prior_request_mm_s:+m.request_mm_s,original_action:+p.chosen,
        original_requested_mm_s:[6,8,12][Math.floor(p.chosen/5)],original_rate_deg_s:((p.chosen%5)-2)*4,
        first_action:+action,first_requested_mm_s:[6,8,12][Math.floor(action/5)],
        first_rate_deg_s:((action%5)-2)*4,first_hold_s:hold,second_action:second,
        second_hold_s:second===''?'':0.8,then:'original_chooser',individual_180s_pass:1,
        minimum_native_gap_mm:+gap,max_stall_controls:+stall});
}
const singles=read('witnesses/witnesses.csv');
const originalStops=new Map(singles.map(r=>[r.id,+r.original_stop_s]));
for(const r of singles){
    assert.equal(r.passed_180s,'1');
    record(r.id,Math.round(r.latest_verified_decision_s/.02),'clearance',+r.original_stop_s,
        r.action,+r.hold_s,'',r.min_gap_mm,r.stall_controls);
}
for(const r of read('witnesses/two-action-witnesses/attempts.csv').filter(r=>r.pass==='1')){
    const id=r.id.replace(/-c\d+$/,'');
    record(id,+r.control,'clearance',originalStops.get(id),r.action,.8,+r.second_action,r.minimum_gap_mm,r.stall_controls);
}
const lateStalls=JSON.parse(readFileSync(path.join(evidence,'witnesses/stall-witnesses/summary.json'),'utf8'));
for(const r of lateStalls.results){
    record(r.case_id+'-'+r.case,r.latest_recovered_control,'stall',r.first_disqualified_s,
        r.winning_action,.8*r.hold_decisions,'',r.minimum_gap_mm,r.maximum_stall_controls);
}
assert.equal(found.size,28);
const cases=Array.from(found.values()).sort((a,b)=>a.id.localeCompare(b.id));
const fields=Object.keys(cases[0]);
writeFileSync(path.join(evidence,'recovery-decisions.csv'),[fields,...cases.map(r=>fields.map(k=>r[k]))]
    .map(row=>row.join(',')).join('\n')+'\n');

// node summarize-forks.mjs RUN EVIDENCE
import fs from 'node:fs';
import path from 'node:path';
import assert from 'node:assert/strict';
import crypto from 'node:crypto';
const [run,evidence]=process.argv.slice(2);if(!run||!evidence)throw Error('Run and evidence directories required');
const read=p=>fs.readFileSync(p,'utf8').trim().split(/\r?\n/);
function csv(file) {const [header,...lines]=read(file),keys=header.split(',');return lines.map(row=>Object.fromEntries(row.split(',').map((v,i)=>[keys[i],v])));}
function store(name,rows){assert(rows.length);const keys=Object.keys(rows[0]);fs.writeFileSync(path.join(evidence,name),[keys.join(','),...rows.map(r=>keys.map(k=>r[k]).join(','))].join('\n')+'\n');}
const by=(a,f)=>{const m=new Map;for(const v of a){const k=f(v);if(!m.has(k))m.set(k,[]);m.get(k).push(v);}return m;};
const total=(a,key)=>a.reduce((n,v)=>n+Number(v[key]),0);
const sign=x=>Number(x)>0;
const sha=p=>crypto.createHash('sha256').update(fs.readFileSync(p)).digest('hex');
fs.mkdirSync(evidence,{recursive:true});
const cpu=csv(path.join(run,'fixed-forks-cpu.csv')),gpu=csv(path.join(run,'fixed-forks.csv'));
assert.equal(cpu.length,54*60);assert.equal(cpu.length,gpu.length);
const states=[],scores=[];
for(const owner of ['parent','candidate'])for(const depth of [72,75,80]){
    const dir=path.join(run,owner+'-'+depth);
    // The original capture labels the motor sample by the differentiation interval.
    // Motor 88 uses beat-filtered velocity, with consecutive rate samples 0.5 s apart.
    for(const row of csv(path.join(dir,'decisions.csv'))){
        const {half_second_mm_s,half_second_reliable,...other}=row;
        states.push({...other,beat_filtered_mm_s:half_second_mm_s,beat_filtered_reliable:half_second_reliable});
    }
    scores.push(...csv(path.join(dir,'scores.csv')));
}
assert.equal(states.length,54);assert.equal(scores.length,810);
const groups=by(cpu,r=>r.id),options=by(scores,r=>r.id);
const baseline=[],modes=[];
for(const s of states){
    const opts=options.get(s.id),tr=groups.get(s.id);
    assert.equal(opts.length,15);assert.equal(tr.length,60);
    const at=tr.filter(r=>r.plan==='held'),pulse=tr.filter(r=>Number(r.hold_decisions)===1);
    const chosen=at.find(r=>r.action===s.chosen);
    const released=pulse.find(r=>r.action===s.chosen);
    assert(chosen&&released);
    const wins=tr.filter(r=>r.plan==='return'&&r.safe_with_15mm_end==='1');
    const single=pulse.filter(r=>r.safe_with_15mm_end==='1');
    const best=single.slice().sort((a,b)=>Number(b.actual_min_gap_mm)-Number(a.actual_min_gap_mm))[0];
    const k=opts.find(r=>r.action===s.chosen);
    baseline.push({...s,forecast_chosen_mm:k.pred_min_gap_mm,chosen_probability:k.source_probability,
        masked_chosen_probability:k.masked_source_probability,chosen_gap_if_held_mm:chosen.actual_min_gap_mm,chosen_held_stop_s:chosen.guard==='2'?chosen.survival_s:'',
        autonomous_stop_s:released.guard==='2'?released.survival_s:'',safe_held_actions:at.filter(r=>r.guard==='0').length,
        predicted_clear_actions:opts.filter(r=>sign(r.pred_min_gap_mm)).length,
        one_pulse_recoveries:single.length,three_pulse_recoveries:wins.filter(r=>r.hold_decisions==='3').length,ten_pulse_recoveries:wins.filter(r=>r.hold_decisions==='10').length,
        best_one_action:best?.action??'',best_one_min_mm:best?.actual_min_gap_mm??'',best_one_end_mm:best?.end_gap_mm??''});
    for(const r of at){const p=opts.find(k=>k.action===r.action);modes.push({id:s.id,owner:r.owner,depth_mm:r.depth_mm,phase:r.phase,control:r.control,action:r.action,
        chosen:Number(r.action===s.chosen),actual_safe:Number(r.guard==='0'),predicted_clear:Number(sign(p.pred_min_gap_mm)),predicted_optimistic_clear:Number(sign(p.pred_optimistic_gap_mm)),
        actual_min_mm:r.actual_min_gap_mm,predicted_min_mm:p.pred_min_gap_mm,actual_minus_pred_mm:r.guard==='0'?Number(r.actual_min_gap_mm)-Number(p.pred_min_gap_mm):'',native_stop_s:r.guard==='2'?r.survival_s:''});}
}
store('critical-decisions.csv',baseline);store('held-action-calibration.csv',modes);
store('policy-scores.csv',scores);store('exact-replays.csv',['parent','candidate'].flatMap(p=>[72,75,80].flatMap(d=>csv(path.join(run,p+'-'+d,'replay.csv')))));
const latest=[];
for(const [key,rs] of by(cpu,r=>[r.owner,r.depth_mm,r.phase].join('/'))){
    const good=rs.filter(r=>r.plan==='return'&&r.safe_with_15mm_end==='1');
    const last=Math.max(...good.map(r=>Number(r.control)));
    const viable=good.filter(r=>Number(r.control)===last);
    const single=viable.filter(r=>r.hold_decisions==='1');
    const e=viable[0];const sameSpeed=single.filter(r=>Math.floor(Number(r.chosen)/5)===Math.floor(Number(r.action)/5));
    const reverse=sameSpeed.find(r=>Number(r.action)%5===4-Number(r.chosen)%5);
    const witness=reverse||sameSpeed[0]||single[0]||e;
    const later=rs.filter(r=>r.plan==='return'&&Number(r.control)>last);
    const s=states.find(r=>r.id===e.id);
    latest.push({owner:e.owner,depth_mm:e.depth_mm,phase:e.phase,last_witness_cue_s:last*.02,source_chosen:e.chosen,
        actual_speed_mm_s:s.actual_mm_s,beat_filtered_mm_s:s.beat_filtered_mm_s,course_deg_s:s.COM_deg_s,effective_radius_mm:s.radius_mm,
        successful_branches:viable.length,successful_one_decision:single.length,later_failed_return_branches:later.length,
        witness_action:witness.action,witness_hold_decisions:witness.hold_decisions,requested_mm_s:witness.request_mm_s,requested_deg_s:witness.request_deg_s,
        witness_actual_min_mm:witness.actual_min_gap_mm,witness_end_mm:witness.end_gap_mm,witness_longest_stall:witness.max_stall_controls,witness_mean_speed_mm_s:witness.mean_rolling_mm_s});
}
store('latest-witnesses.csv',latest);
function compare(cpu,gpu) {
    assert.equal(cpu.length,gpu.length);let flip=0,fault=0,far=0,sub=0,mm=0,min=0,safe15=0;const flagged=[];
    for(let i=0;i<cpu.length;++i){const a=cpu[i],b=gpu[i];assert.deepEqual([a.id,a.action,a.hold_decisions],[b.id,b.action,b.hold_decisions]);
        const f=a.guard!==b.guard,p=a.pass!==b.pass,q=a.safe_with_15mm_end!==b.safe_with_15mm_end,subd=Math.abs(+a.accepted_substeps- +b.accepted_substeps),
        d=Math.abs(+a.end_gap_mm- +b.end_gap_mm),g=Math.abs(+a.actual_min_gap_mm- +b.actual_min_gap_mm);
        if(f||p||q||subd>1||d>.25||g>.25)far++;
        if(f||p||q)flagged.push({id:a.id,action:a.action,hold:a.hold_decisions,cpu_fault:a.guard,gpu_fault:b.guard,cpu_pass:a.pass,gpu_pass:b.pass,cpu_safe15:a.safe_with_15mm_end,gpu_safe15:b.safe_with_15mm_end});
        flip+=p;fault+=f;safe15+=q;sub=Math.max(sub,subd);mm=Math.max(mm,d);min=Math.max(min,g);}
    return {rows:cpu.length,pass_mismatch:flip,fault_mismatch:fault,safe15_mismatch:safe15,rows_outside_diagnostic_agreement:far,max_accepted_step_delta:sub,max_end_gap_delta_mm:mm,max_min_gap_delta_mm:min,flagged};}
const pc=compare(cpu,gpu);
const distinct=u=>new Set(u.map(r=>r.id)).size;
const calibration=Object.fromEntries([...by(modes,r=>r.owner)].map(([k,rr])=>[k,{rows:rr.length,ground_clear:rr.filter(r=>r.actual_safe).length,
    correctly_clear:rr.filter(r=>r.actual_safe&&r.predicted_clear).length,ground_stop:rr.filter(r=>!r.actual_safe).length,correctly_stop:rr.filter(r=>!r.actual_safe&&!r.predicted_clear).length,
    chosen_false_safe:rr.filter(r=>r.chosen&&r.predicted_clear&&!r.actual_safe).length}]));
const report={branches:cpu.length,source_decisions:states.length,single_request_then_restore_latest_witness_seconds:[...new Set(latest.map(r=>r.last_witness_cue_s))],critical_ablated_candidate_decision_changes:states.filter(r=>r.id.startsWith('candidate')&&r.chosen!==r.masked_chosen).length,
    critical_candidate_decisions:states.filter(r=>r.id.startsWith('candidate')).length,held24_predicted_vs_actual:calibration,cpu_vs_gpu:pc,
    candidate_one_pulse_witness_decisions:distinct(cpu.filter(r=>r.owner==='candidate'&&r.plan==='return'&&r.hold_decisions==='1'&&r.safe_with_15mm_end==='1')),
    verified_checkpoints:{motor:sha('flexible-tail-preview/live_data/exploration-motor-88.bin'),parent:sha('assets/research-evidence/pond-flexible-tail-three-depth-exploration-v1/data/training/actor-128.bin'),candidate:sha('assets/research-evidence/pond-flexible-tail-maneuver-room-v1/training/actor-8.bin')}};
const reserved=path.join(run,'unseen','forks-cpu.csv.json');
if(fs.existsSync(reserved)){const uc=csv(path.join(run,'unseen','forks-cpu.csv')),ug=csv(path.join(run,'unseen','forks.csv'));report.reserved_cpu_vs_gpu=compare(uc,ug);}
if(fs.existsSync(path.join(run,'two-actions.csv'))){
    const followup=path.join(evidence,'followup');
    fs.mkdirSync(followup,{recursive:true});
    for(const name of ['tree-states.tsv','two-actions.csv','short-trees/edges.csv','short-trees/cases.csv']){
        fs.copyFileSync(path.join(run,name),path.join(followup,path.basename(name)));
    }
    const sequential=csv(path.join(run,'two-actions.csv'));
    const selected=[];
    for(const [id,plans] of by(sequential.filter(r=>r.id.endsWith('p8-c200')),r=>r.id)){
        const successes=plans.filter(r=>r.pass_end15==='1');
        assert(successes.length);
        const target=id.startsWith('candidate')?'0':id==='parent-75-p8-c200'?'2':'1';
        const witness=successes.find(r=>r.first==='4'&&r.second===target);
        assert(witness);
        selected.push({...witness,fork_at_s:4,positive_40s_sequences:successes.length,surviving_first_actions:1});
    }
    assert.equal(selected.length,6);
    store('latest-two-action-witnesses.csv',selected);
    const tree=csv(path.join(run,'short-trees','cases.csv'));
    report.sequential_search={latest_fixed_phase8_witness_s:4,latest_fixed_phase9_witness_s:3.2,exact_states:tree.length,
        exhausted_states:tree.filter(r=>r.all_options_exhausted==='1').map(r=>r.id),edge_or_depth_limited_states:tree.filter(r=>r.all_options_exhausted!=='1').map(r=>r.id),
        native_search_edges:total(tree,'expanded_action_edges'),two_request_continuations:sequential.length,
        two_request_40s_end15_positive:sequential.filter(r=>r.pass_end15==='1').length};
    const source=['tools/pond-shore-root-cause/short-tree.cpp','tools/pond-shore-root-cause/pair-recovery.cpp','tools/pond-shore-root-cause/summarize-forks.mjs','tools/pond-shore-root-cause/CMakeLists.txt'];
    const files=['tree-states.tsv','two-actions.csv','short-trees/edges.csv','short-trees/cases.csv','native/Release/shore_short_tree.exe','native/Release/shore_pair_recovery.exe'].map(n=>path.join(run,n));
    fs.writeFileSync(path.join(followup,'bindings.json'),JSON.stringify([...source,...files].map(file=>({path:file.replaceAll('\\','/'),sha256:sha(file)})),null,2)+'\n');
}
fs.writeFileSync(path.join(evidence,'summary.json'),JSON.stringify(report,null,2)+'\n');
for(const f of ['fixed-forks.csv','fixed-forks-cpu.csv','fixed-forks.csv.json','fixed-forks-cpu.csv.json','fixed-forks.csv.parity.csv'])fs.copyFileSync(path.join(run,f),path.join(evidence,f));
console.log(JSON.stringify({...report,cpu_vs_gpu:{...report.cpu_vs_gpu,flagged:report.cpu_vs_gpu.flagged.length},reserved_cpu_vs_gpu:report.reserved_cpu_vs_gpu?{...report.reserved_cpu_vs_gpu,flagged:report.reserved_cpu_vs_gpu.flagged.length}:null},null,2));

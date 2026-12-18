// Read existing native receipts and traces only. Run from the worktree root.
import fs from 'node:fs';
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';

const base='build/flexible-tail/motor-speed-error-v1';
const original=base+'/study', resumed=base+'/verified-continuation/study';
const roots=[original,resumed];
const out='assets/research-evidence/pond-flexible-tail-motor-speed-error-v1';
const prior='assets/research-evidence/pond-flexible-tail-motor-diversity-v1';
const motor='flexible-tail-preview/live_data/exploration-motor-88.bin';
const sha=f=>createHash('sha256').update(fs.readFileSync(f)).digest('hex');
const read=(root,file)=>JSON.parse(fs.readFileSync(root+'/'+file,'utf8'));
const csv=file=>{
  const [header,...lines]=fs.readFileSync(file,'utf8').trim().split(/\r?\n/);
  const keys=header.split(',');
  return lines.map(line=>Object.fromEntries(line.split(',').map((v,i)=>
    [keys[i],v!==''&&Number.isFinite(+v)?+v:v])));
};
const avg=a=>a.reduce((s,v)=>s+v,0)/a.length, r=x=>Math.round(x*1000)/1000;
const take=(a,key)=>r(avg(a.map(q=>q[key]))),sum=(a,key)=>a.reduce((p,c)=>p+c[key],0);
const grid=(root,u)=>csv(root+'/grid-'+u+'.csv');
const actor=(root,u)=>root+'/training/actor-'+u+'.bin';
const label=root=>root===original?'original':'continuation';
const logical=(root,u)=>({update:(root===original?0:16)+u,segment:label(root),local_update:u});
const last=32;
function save(file,data){
  fs.mkdirSync(out+'/'+file.slice(0,Math.max(0,file.lastIndexOf('/'))),{recursive:true});
  const dst=out+'/'+file;
  if(fs.existsSync(dst))assert(fs.readFileSync(dst).equals(Buffer.from(data)),dst);
  else fs.writeFileSync(dst,data,{flag:'wx'});
}
function table(file,rows){
  const keys=Object.keys(rows[0]);
  save(file+'.csv',[keys,...rows.map(a=>keys.map(k=>a[k]).join(','))].join('\n')+'\n');
}
const copy=(root,file,dst=label(root)+'/'+file)=>save(dst,fs.readFileSync(root+'/'+file));

// CDRLCKP1 header, FTYO nonlinear program, 96 frozen linear skip weights,
// then the trainable 31x16 + 16x3 network in row-major order.
function parseMotor(file,version){
  const b=fs.readFileSync(file);
  assert.equal(b.subarray(0,8).toString(),'CDRLCKP1');
  assert.equal(b.readBigUInt64LE(8),BigInt(b.length-24));
  let h=14695981039346656037n;
  for(const byte of b.subarray(24))h=BigInt.asUintN(64,(h^BigInt(byte))*1099511628211n);
  assert.equal(b.readBigUInt64LE(16),h);
  assert.deepEqual(Array.from({length:6},(_,i)=>b.readUInt32LE(24+4*i)),
    [0x4f594654,version,5,version-1,31,3]);
  assert.equal(b.readUInt32LE(48),version===4?7:6);
  assert.equal(b.readBigUInt64LE(72),96n);
  assert.equal(b.readBigUInt64LE(464),563n);
  assert.equal(b.length,472+4*563);
  const weights=Array.from({length:563},(_,i)=>b.readFloatLE(472+4*i));
  assert(weights.every(Number.isFinite));
  return {fixed:b.subarray(52,472), weights};
}
const column=Array.from({length:16},(_,row)=>31*row+17);
const parent=parseMotor(motor,3);
const columns=[];
function checkActor(root,session,u){
  const model=parseMotor(actor(root,u),4);
  const meta=read(root,'training/actor-'+u+'.metadata.json');
  assert.equal(meta.update,u);
  assert.equal(meta.task_identity,session.task_identity);
  assert.equal(meta.weight_format,'FTYO4');
  assert.equal(meta.study,'speed-error');
  assert.equal(meta.feature_schema,3);
  assert(model.fixed.equals(parent.fixed),'Frozen base, skip or material changed');
  if(u===0&&root===original){
    for(let i=0;i<563;i++)
      assert.equal(model.weights[i],column.includes(i)?0:parent.weights[i],'Initial weight '+i);
  }
  const w=column.map(i=>model.weights[i]);
  if(root===resumed&&u===0)return;
  columns.push({...logical(root,u),nonzero:w.filter(v=>v!==0).length,l2:Math.hypot(...w),
    max_abs:Math.max(...w.map(Math.abs)),...Object.fromEntries(w.map((v,i)=>['row_'+i,v]))});
}
assert.equal(sha(motor),'01b74a18e83933e41734a29e9b6fb9abdb9951dc2ab306d4f0cf4505015c561e');

// The original process lost the frozen skip during local 17–24. None of the
// original branch after 16 can supply a row to a verified table.
const mismatch=read(original,'exposure-24.json'),diagnostic=read(original,'diagnostic-zero-17-24.json');
assert(mismatch.exit!==0&&mismatch.stderr.includes('mismatch at 17'));
assert(diagnostic.exit===0&&diagnostic.args.includes('diagnose-zero-skip'));
const zeros=csv(original+'/diagnostic-zero-17-24.csv');
for(let u=17;u<=24;u++){
  const rows=zeros.filter(row=>row.update===u);
  assert(sum(rows,'count')===65536&&rows.every(row=>row.exact_endpoints===1024));
}
const discarded=read(original,'training/result.json');
assert.equal(discarded.updates_completed,32);
const rejected={original_updates:[17,32],first_mismatch:17,zero_skip_reproduced:[17,24],
  zero_skip_endpoints:8192,excluded_descendants:[25,32],sampled_actions:discarded.sampled_actions-16*65536,
  training_seconds:read(original,'train-24.json').wall_s+read(original,'train-32.json').wall_s};

const sessions=roots.map(root=>read(root,'result-16.json'));
assert.notEqual(sessions[0].task_identity,sessions[1].task_identity);
assert.equal(sha(actor(original,16)),sha(actor(resumed,0)));
assert.equal(sessions[1].sampling_update_origin,sessions[0].sampling_update_origin+16);
assert.equal(sessions[1].imported_actor_steps,sessions[0].optimizer_steps);
assert.equal(sessions[1].imported_critic_steps,sessions[0].critic_optimizer_steps);
const handoff=original+'/training/checkpoints/session-16.bin';
const payload=fs.readFileSync(handoff).readBigUInt64LE(16);
const parentPayload=fs.readFileSync(resumed+'/training/fork-equivalence.json','utf8')
    .match(/"parent_payload_checksum"\s*:\s*(\d+)/);
assert(parentPayload&&BigInt(parentPayload[1])===payload,'Parent checkpoint checksum mismatch');
const identity={actor_sha256:sha(actor(original,16)),session_sha256:sha(handoff),
  parent_task:sessions[0].task_identity,continuation_task:sessions[1].task_identity};
const costs={training:0,verification:0,reconstruction:0,skills:0,grid:0,transfer:0,surge:0};
const exp=[],updates=[],times=new Map(),surges=new Map(),blocks=[8,16];
for(const [index,root] of roots.entries()){
  const session=sessions[index], fork=read(root,'training/fork-equivalence.json');
  const pins=read(root,'protected.json');
  assert(pins.length>0);
  for(const p of pins)assert.equal(sha(p.Path).toUpperCase(),p.Hash);
  assert.equal(session.practice,'diverse-requests-v1');
  assert.equal(session.worlds,1024);
  assert.equal(session.parent_update,index===0?88:16);
  assert.equal(session.updates_completed,16);
  assert.equal(session.sampled_actions,16*65536);
  assert(fork.pass&&fork.native_worlds_bit_exact&&fork.critic_bit_exact);
  assert(fork.deterministic_controller_means_exact&&fork.optimizer_coordinate_transfer_exact);
  if(root===original)assert.equal(fork.zeroed_actor_column,17);
  else assert(fork.actor_parameter_transfer_exact&&!('zeroed_actor_column' in fork));
  if(root===original||fs.existsSync(root+'/verify.json')){
    const verify=read(root,'verify.json');
    assert(verify.exit===0&&read(root,'verification/verification.json').pass);
    costs.verification+=verify.wall_s;
  }
  const skills=Array.from({length:17},(_,u)=>u).filter(u=>fs.existsSync(root+'/skills-'+u+'.json'));
  for(const u of [0,...blocks])assert(skills.includes(u),'Missing skills at '+u);
  times.set(root,skills);
  const surge=read(root,'surge/receipt.json');
  assert.equal(surge.optimizer_steps,0);
  for(const p of surge.inputs)assert.equal(sha(p.file).toUpperCase(),p.sha256);
  const included=surge.updates.filter(u=>u>=0&&u<=16);
  assert(included.includes(0)&&included.includes(16)&&new Set(included).size===included.length);
  surges.set(root,included);
  // Native surge receipt covers a shared prefix and the full parallel invocation.
  costs.surge+=surge.wall_s;
  const rows=csv(root+'/training/updates.csv').filter(row=>row.update<=16);
  assert.deepEqual(rows.map(q=>q.update),Array.from({length:16},(_,i)=>i+1));
  for(const row of rows){
    const id=logical(root,row.update);
    assert.equal(row.logical_samples,row.update*65536);
    updates.push({...id,...row,update:id.update,logical_samples:id.update*65536});
  }
  for(const u of blocks){
    const train=read(root,'train-'+u+'.json'),replay=read(root,'exposure-'+u+'.json');
    assert(train.exit===0&&replay.exit===0);
    assert.deepEqual(replay.args.slice(4,6),[String(u-7),String(u)]);
    assert(!replay.args.includes('diagnose-zero-skip'));
    costs.training+=train.wall_s;
    costs.reconstruction+=replay.seconds;
    if(root===resumed){
      const skip=read(root,'training/gpu-skip-'+u+'.json');
      assert(skip.exact_before_and_after&&skip.elements===96&&skip.update===u);
      assert.equal(skip.checksum,session.frozen_skip_checksum);
    }
    for(const row of csv(root+'/exposure-'+u+'.csv')){
      assert(row.update>u-8&&row.update<=u);
      exp.push({...row,...logical(root,row.update)});
    }
  }
}
costs.physics=sum(updates,'physics_gpu_ms')/1000;
costs.network=sum(updates,'network_gpu_ms')/1000;
costs.ppo=sum(updates,'optimization_gpu_ms')/1000;
assert.deepEqual(updates.map(q=>q.update),Array.from({length:last},(_,i)=>i+1));
for(const u of updates){
  const group=exp.filter(q=>q.update===u.update);
  assert.equal(sum(group,'count'),65536);
  assert(group.every(q=>q.exact_endpoints===1024&&Math.abs(q.mean_reward-u.reward_mean)<1e-7));
}
const exposure=Object.fromEntries(['count','over30','over60','over90','positive90','over120','over150','zero_signal','changes','speed_changes','rate_changes','reversals','releases','launches'].map(k=>[k,sum(exp,k)]));
assert.equal(exposure.count,last*65536);
const maxError=Math.max(...exp.map(q=>q.max_abs));
const commands=[-8,-4,-2,0,2,4,8].map(rate=>({rate,decisions:sum(exp.filter(q=>q.rate===rate),'count')}));
function stats(v){
  const n=sum(v,'samples'),below=sum(v,'below3');
  return {legs:v.length,finished:v.filter(q=>q.status==='complete').length,samples:n,
    speed_error:r(v.reduce((s,q)=>s+q.speed_mae*q.samples,0)/n),
    lag:r(v.reduce((s,q)=>s+q.mean_abs_lag_deg*(q.samples-q.below3),0)/(n-below)),
    over20:sum(v,'over20'),below3:below,end_lag:r(avg(v.filter(q=>q.leg===4).map(q=>q.last_abs_lag_deg))),
    clearance:r(Math.min(...v.map(q=>q.min_gap_mm)))};
}
const checkpoints=[],groups=[],directions=[],skills=[],incidents=[];
const baseline=grid(original,0);
for(const [index,root] of roots.entries()){
 for(let u=0;u<=16;u++){
  const id=logical(root,u);
  checkActor(root,sessions[index],u);
  const g=grid(root,u),a=g.filter(q=>q.request===8),v=csv(root+'/transfer-'+u+'.csv');
  for(const kind of ['grid','transfer']){
    const log=read(root,kind+'-'+u+'.json');
    assert.equal(log.exit,0);assert.equal(log.exeHash,sha(log.exe));assert.equal(log.actor,sha(actor(root,u)));
    costs[kind]+=log.seconds;
  }
  assert(g.length===36&&g.every(q=>q.samples===25&&!q.fault&&q.min_gap_mm>0));
  assert.equal(v.length,120);
  for(const key of ['phase','request','rate'])assert.deepEqual(g.map(q=>q[key]),baseline.map(q=>q[key]));
  if(root===resumed&&u===0){
    assert.deepEqual(g,grid(original,16));
    assert.deepEqual(v,csv(original+'/transfer-16.csv'));
    continue;
  }
  const lost=g.filter((q,i)=>baseline[i].motion&&!q.motion).length;
  const tr=stats(v);
  checkpoints.push({...id,grid_pass:sum(g,'motion'),grid_lost:lost,grid_speed_error:take(g,'speed_mae'),
     grid_lag:take(g,'lag_deg'),grid_in20:sum(g,'within20'),grid_motion_and_speed:g.filter(q=>q.motion&&q.speed_mae<=.2*q.request).length,
     fixed_pass:sum(a,'motion'),fixed_lag:take(a,'lag_deg'),fixed_speed_error:take(a,'speed_mae'),
     changing_error:tr.speed_error,changing_lag:tr.lag,changing_end_lag:tr.end_lag,changing_over20:tr.over20,finished_legs:tr.finished});
  for(const lag of [-159,-103,0,103,159])groups.push({study:'speed-error',...id,initial:lag,...stats(v.filter(z=>z.initial_lag_deg===lag))});
  groups.push({study:'speed-error',...id,initial:'all',...tr});
  for(const rate of [-8,-4,-2,2,4,8])for(const speed of [6,8,12]){
    const q=g.filter(z=>z.rate===rate&&z.request===speed);assert.equal(q.length,2);
    directions.push({...id,speed,rate,actual_speed:take(q,'mean_speed'),error:take(q,'speed_mae'),actual_rate:take(q,'actual_rate'),lag:take(q,'lag_deg'),passed:sum(q,'motion')});
  }
  if(!times.get(root).includes(u))continue;
  const skill=read(root,'skills-'+u+'.json');
  assert.equal(skill.exit,0);
  costs.skills+=skill.wall_s;
  const hash=sha(skill.arguments[2]);
  assert(hash===sha(actor(root,u))||(u===0&&hash===sha(motor)));
  const q=read(root,'eval-'+u+'/result.json'),probes=csv(root+'/eval-'+u+'/program-probes.csv');
  const win=csv(root+'/eval-'+u+'/program-probe-windows.csv'),rates=win.filter(z=>z.case.startsWith('rate_'));
  assert.equal(sum(rates,'motion_pass'),sum(a,'motion'));assert.equal(q.global_faults,0);
  const starts=csv(root+'/eval-'+u+'/windows.csv').filter(z=>z.policy==='candidate'&&/^(bent|neutral)/.test(z.case)&&z.window==='onward_or_final');
  assert.equal(starts.length,8);
  const cases=csv(root+'/eval-'+u+'/cases.csv').filter(z=>z.policy==='candidate');
  skills.push({...id,swim:q.candidate_straight_retention,launch:q.candidate_from_rest_passes,launch_speed:take(starts,'projected_mm_s'),
     turn15:q.candidate_main_15_passes,turn30:q.candidate_main_30_passes,turn60:q.candidate_main_60_passes,turn90:q.candidate_main_90_passes,
     legacy:q.candidate_turn_passes,fixed_right:sum(a.filter(q=>q.rate<0),'motion'),fixed_left:sum(a.filter(q=>q.rate>0),'motion'),
     alternating:sum(probes.filter(z=>z.case.startsWith('alternating_')),'passed_legs'),
     bank:sum(probes.filter(z=>z.case.startsWith('bank_')),'passed_legs'),tilt:Math.max(...cases.map(z=>z.peak_tilt_deg)),
     depth:Math.max(...cases.map(z=>z.peak_depth_error_mm))});
}
if(root===resumed){
  const skill=read(root,'skills-0.json');
  assert.equal(skill.exit,0);
  assert.equal(sha(skill.arguments[2]),sha(actor(original,16)));
  costs.skills+=skill.wall_s;
  for(const file of ['windows','program-probe-windows','program-probes','cases']){
    assert.deepEqual(csv(root+'/eval-0/'+file+'.csv'),csv(original+'/eval-16/'+file+'.csv'));
  }
}
for(const u of surges.get(root)){
  const id=logical(root,u);
  const s=csv(root+'/surge/surge-'+u+'.csv'),hi=s.filter(q=>q.initial_error===120),lo=s.filter(q=>q.initial_error===-120);
  assert(s.length===33&&hi.length===16&&lo.length===16&&s.every(q=>q.update===u));
  if(root===resumed&&u===0){
    assert.deepEqual(s.map(row=>({...row,update:16})),csv(original+'/surge/surge-16.csv'));
    continue;
  }
  incidents.push({...s[0],...id,positive:take(hi,'peak_6p4'),negative:take(lo,'peak_6p4'),
    positive_over20:hi.filter(q=>q.peak_6p4>=20).length});
}

}
assert.equal(checkpoints.length,33);
assert.equal(columns.length,33);

// Compare only matching checkpoints and suites. Never substitute a nearby update.
const comparison=[];
for(const [suite,rows,metrics] of [
  ['checkpoints',checkpoints,['grid_pass','grid_speed_error','grid_motion_and_speed','fixed_pass',
    'changing_error','changing_lag','changing_end_lag','changing_over20','finished_legs']],
  ['skills',skills,['swim','launch','launch_speed','turn15','turn30','turn60','turn90','fixed_right','fixed_left','tilt','depth']],
  ['surge',incidents,['speed_at_1510p4','elapsed_s','fault','positive','negative','positive_over20']]
]){
  const previous=csv(prior+'/'+suite+'.csv');
  for(const row of rows){
    const old=previous.find(v=>v.update===row.update);
    if(!old)continue;
    for(const metric of metrics){
      const before=old[metric],after=row[metric];
      assert(before!==undefined&&after!==undefined);
      if(row.update===0)assert.equal(after,before,'Fork baseline mismatch '+metric);
      comparison.push({suite,update:row.update,segment:row.segment,local_update:row.local_update,metric,diversity:before,speed_error_input:after,
        delta:Number.isFinite(before)&&Number.isFinite(after)?r(after-before):''});
    }
  }
}
table('skills',skills);table('checkpoints',checkpoints);table('directions',directions);table('changing',groups);
table('surge',incidents);table('exposure',exp);table('column-17',columns);table('comparison',comparison);
table('learning',updates.map(o=>Object.fromEntries(Object.entries(o).filter(([k])=>!/^p\d+$/.test(k)))));
const result={updates:last,worlds:1024,exposure,maxError,commands,seconds:costs,
  handoff:identity,segments:roots.map((root,i)=>({run:root,first_logical:i*16+1,last_logical:i*16+16,
      first_local:1,last_local:16,task_identity:sessions[i].task_identity})),
  excluded:rejected,training_seconds_including_excluded:costs.training+rejected.training_seconds,
  speed_error_column:{index:17,initial:columns[0],final:columns.at(-1)},protected:true,adopted:false};
save('summary.json',JSON.stringify(result,null,2)+'\n');
for(const root of roots){
  for(const file of ['training/fork-equivalence.json','protected.json','surge/receipt.json','verify.json','verification/verification.json'])
    if(fs.existsSync(root+'/'+file))copy(root,file);
  for(const u of blocks){
    for(const kind of ['train','exposure','result'])copy(root,kind+'-'+u+'.json');
    if(root===resumed)copy(root,'training/gpu-skip-'+u+'.json');
  }
  for(const u of times.get(root)){
    copy(root,'training/actor-'+u+'.bin');
    copy(root,'training/actor-'+u+'.metadata.json');
    if(u===4||u===16)copy(root,'training/checkpoints/session-'+u+'.bin');
    for(const type of ['transfer','grid'])copy(root,type+'-'+u+'.csv');
    copy(root,'skills-'+u+'.json');
  }
  for(const u of surges.get(root))copy(root,'surge/surge-'+u+'.csv');
}
copy(resumed,'training/result.json');
copy(resumed,'training/checkpoints/session-13.bin');
for(const file of ['probe.csv','probe.json','processes.jsonl'])copy(resumed,'feedback-probe/'+file);
const probes=csv(resumed+'/feedback-probe/probe.csv');
assert.equal(probes.length,4);
for(const link of read(resumed,'feedback-probe/probe.json').links){
  assert.equal(link.source,sha(actor(resumed,link.update-16)));
  const tmp=resumed+'/feedback-probe/actor-'+link.id+'.bin';
  assert.equal(link.scratch,sha(tmp));
  const originalModel=parseMotor(actor(resumed,link.update-16),4);
  const test=parseMotor(tmp,4);
  assert(test.fixed.equals(originalModel.fixed));
  for(let i=0;i<563;i++)assert.equal(test.weights[i],link.muted&&column.includes(i)?0:originalModel.weights[i]);
  const report=probes.find(p=>p.update===link.update&&p.feedback===(link.muted?'muted':'active'));
  assert(report);
  const incident='feedback-probe/incident/surge-'+link.id+'.csv';
  const row=csv(resumed+'/'+incident)[0];
  for(const key of ['speed_at_1510p4','elapsed_s','fault'])assert.equal(row[key],report[key]);
  copy(resumed,incident);
  copy(resumed,'feedback-probe/grid-'+link.id+'.csv');
}
for(const file of ['exposure-24.json','synchronized-24.json','diagnostic-zero-17-24.json','diagnostic-zero-17-24.csv',
    'isolated-18-24.json','isolated-25-32.json','result-24.json','result-32.json','train-24.json','train-32.json','training/result.json'])
  copy(original,file,'excluded/'+file);
console.log(result);console.table(skills);console.table(incidents);

// Run from the worktree root after the native assessments. --check only validates.
import fs from 'node:fs';
import {dirname} from 'node:path';
import {createHash} from 'node:crypto';
import assert from 'node:assert/strict';

const root='build/flexible-tail/motor-split-v1/study';
const out='assets/research-evidence/pond-flexible-tail-motor-split-v1';
const prior='assets/research-evidence/pond-flexible-tail-motor-speed-error-v1';
const motor='flexible-tail-preview/live_data/exploration-motor-88.bin';
const parent=prior+'/continuation/training/actor-13.bin';
const handoff=prior+'/continuation/training/checkpoints/session-13.bin';
const sha=file=>createHash('sha256').update(fs.readFileSync(file)).digest('hex');
const raw=file=>fs.readFileSync(file,'utf8');
const read=file=>JSON.parse(raw(root+'/'+file));
const have=file=>fs.existsSync(root+'/'+file);
const actor=u=>'training/actor-'+u+'.bin';
function csv(file){
  const [header,...lines]=raw(file).trim().split(/\r?\n/);
  const keys=header.split(',');
  return lines.map(line=>{
    const cells=line.split(',');
    assert.equal(cells.length,keys.length,file);
    return Object.fromEntries(cells.map((v,i)=>[keys[i],v!==''&&Number.isFinite(+v)?+v:v]));
  });
}
const rows=file=>csv(root+'/'+file+'.csv');
const round=x=>Math.round(x*1000)/1000;
const sum=(a,k)=>a.reduce((s,row)=>{assert(Number.isFinite(row[k]),k);return s+row[k]},0);
function mean(a,k){
  const measured=a.filter(row=>row[k]!=='');
  return measured.length?round(sum(measured,k)/measured.length):'';
}
const files=new Map();
const copy=file=>files.set(file,fs.readFileSync(root+'/'+file));
function table(file,data){
  const keys=Object.keys(data[0]);
  files.set(file+'.csv',Buffer.from([keys,...data.map(row=>keys.map(k=>{
    assert(row[k]!==undefined&&!Number.isNaN(row[k]),file+' '+k);
    return row[k];
  }))].map(a=>a.join(',')).join('\n')+'\n'));
}
// Do not round 64-bit payload identities through JavaScript numbers.
function checksum(file,key){
  const text=raw(root+'/'+file).match(new RegExp('"'+key+'"\\s*:\\s*(\\d+)'));
  assert(text,key+' missing in '+file);
  return BigInt(text[1]);
}
const session=read('training/result.json'),fork=read('training/fork-equivalence.json');
const last=session.updates_completed;
assert.equal(sha(motor),'01b74a18e83933e41734a29e9b6fb9abdb9951dc2ab306d4f0cf4505015c561e');
assert.equal(sha(parent),'d735a2b0e61c6341426da6627b95dca5358460ef5951b26df1501e49257f6dee');
assert.equal(sha(handoff),'f7abdf2d291951be4ea1f849e0d8f66bbc4b1c234bc54408b8710d3637838357');
assert.equal(checksum('training/fork-equivalence.json','parent_payload_checksum'),
  fs.readFileSync(handoff).readBigUInt64LE(16));
assert(fork.pass&&fork.native_worlds_bit_exact&&fork.critic_bit_exact);
assert(fork.split_projection_exact&&fork.steering_mean_exact&&fork.actor_adam_reset);
assert.equal(session.imported_actor_steps,0);
assert.equal(session.study_actor_steps,session.optimizer_steps);
assert.equal(session.parent_update,13);
assert.equal(session.sampling_update_origin,701);
assert.equal(session.practice,'diverse-requests-v1');
assert.equal(session.worlds,1024);
assert.equal(session.rollout_decisions_per_world,64);
assert(last>0&&last<=32&&last%8===0);
assert.equal(session.sampled_actions,last*65536);
const pins=read('protected.json');
assert(pins.length>0);
for(const p of pins)assert.equal(sha(p.Path).toUpperCase(),p.Hash);
for(const file of ['protected.json','training/result.json','training/fork-equivalence.json'])copy(file);
const blocks=Array.from({length:last/8},(_,i)=>(i+1)*8);
const steps=Array.from({length:last+1},(_,i)=>i);
// Independently check the serialized structure, including the fixed linear
// path which previously coupled heading error directly to propulsion.
const propulsion=new Set([5,6,13,15,16,17]);
const original=fs.readFileSync(parent);
const structure=[];
const readFloats=(b,offset,n)=>Array.from({length:n},(_,i)=>b.readFloatLE(offset+4*i));
const sourceWeights=readFloats(original,472,563),sourceSkip=readFloats(original,80,96);
const projected=Array(1123).fill(0),enabled=new Set();
function connect(index,weight){projected[index]=weight;enabled.add(index);}
for(let j=0;j<32;j++){
  for(let col=0;col<31;col++)if(j<16?col<18:propulsion.has(col))
    connect(j*31+col,sourceWeights[(j%16)*31+col]);
  connect(992+j,sourceWeights[496+j%16]);
}
for(let head=0;head<3;head++){
  for(let j=0;j<16;j++)connect(1024+head*32+(head?16:0)+j,sourceWeights[512+head*16+j]);
  connect(1120+head,sourceWeights[560+head]);
  if(head)for(let c=0;c<31;c++)if(!propulsion.has(c))sourceSkip[head*31+c]=0;
}
assert.equal(enabled.size,467);
for(const u of steps){
  const buf=fs.readFileSync(root+'/'+actor(u));
  assert.equal(buf.length,472+4*1123);
  assert.deepEqual(Array.from({length:7},(_,j)=>buf.readUInt32LE(24+4*j)),[0x4f594654,5,6,4,31,3,8]);
  assert.equal(buf.readBigUInt64LE(464),1123n);
  assert.deepEqual(readFloats(buf,80,96),sourceSkip);
  const params=readFloats(buf,472,1123);
  assert(params.every((w,j)=>Number.isFinite(w)&&(enabled.has(j)||w===0)));
  if(!u)assert.deepEqual(params,projected);
  const changed=[...enabled].filter(j=>params[j]!==projected[j]);
  const steering=changed.filter(j=>j<992?j<496:j<1024?j<1008:j<1120?j<1056:j===1120);
  structure.push({update:u,masked_zeros:1123-enabled.size,steering_changed:steering.length,
    propulsion_changed:changed.length-steering.length,linear_path_projected:true});
}
assert(fork.split_projection_exact&&fork.steering_mean_exact&&fork.actor_adam_reset&&session.imported_actor_steps===0);
assert.equal(session.study_actor_steps,session.optimizer_steps);
assert(structure.at(-1).steering_changed>0 && structure.at(-1).propulsion_changed>0);
table('structure',structure);
const costs={training:0,verification:0,reconstruction:0,skills:0,grid:0,transfer:0,surge:0};
if(have('verify.json')){
  const receipt=read('verify.json');
  assert(receipt.exit===0&&read('verification/verification.json').pass);
  costs.verification=receipt.wall_s;
  copy('verify.json');copy('verification/verification.json');
  copy('verification/fork-equivalence.json');
}
const updates=rows('training/updates');
assert.deepEqual(updates.map(q=>q.update),steps.slice(1));
const exp=[];
for(const u of blocks){
  const train=read('train-'+u+'.json'), replay=read('exposure-'+u+'.json');
  assert(train.exit===0&&replay.exit===0);
  assert.deepEqual(replay.args.slice(4,6),[String(u-7),String(u)]);
  assert(!replay.args.includes('diagnose-zero-skip'));
  costs.training+=train.wall_s;
  costs.reconstruction+=replay.seconds;
  const skipFile='training/gpu-skip-'+u+'.json',skip=read(skipFile);
  assert(skip.exact_before_and_after&&skip.elements===96&&skip.update===u);
  assert.equal(checksum(skipFile,'checksum'),checksum('training/result.json','frozen_skip_checksum'));
  const block=rows('exposure-'+u);
  assert(block.every(x=>x.update>u-8&&x.update<=u));
  exp.push(...block);
  for(const file of ['train-'+u+'.json','exposure-'+u+'.json',skipFile])copy(file);
  if(have('result-'+u+'.json'))copy('result-'+u+'.json');
}
costs.physics=sum(updates,'physics_gpu_ms')/1000;
costs.network=sum(updates,'network_gpu_ms')/1000;
costs.ppo=sum(updates,'optimization_gpu_ms')/1000;
for(const u of updates){
  const group=exp.filter(q=>q.update===u.update);
  assert.equal(u.logical_samples,u.update*65536);
  assert.equal(sum(group,'count'),65536);
  assert(group.every(q=>q.exact_endpoints===1024&&Math.abs(q.mean_reward-u.reward_mean)<1e-7));
}
const exposure=Object.fromEntries(['count','over30','over60','over90','positive90','over120','over150',
  'zero_signal','changes','speed_changes','rate_changes','reversals','releases','launches'].map(k=>[k,sum(exp,k)]));
assert.equal(exposure.count,session.sampled_actions);
const commands=[-8,-4,-2,0,2,4,8].map(rate=>({rate,decisions:sum(exp.filter(q=>q.rate===rate),'count')}));
assert.equal(sum(commands,'decisions'),session.sampled_actions);

function transfer(v){
  const n=sum(v,'samples'),below=sum(v,'below3');
  const gaps=v.map(q=>q.min_gap_mm).filter(Number.isFinite);
  return {legs:v.length,finished:v.filter(q=>q.status==='complete').length,samples:n,
    speed_error:n?round(v.reduce((s,q)=>s+q.speed_mae*q.samples,0)/n):'',
    lag:n>below?round(v.reduce((s,q)=>s+q.mean_abs_lag_deg*(q.samples-q.below3),0)/(n-below)):'',
    over20:sum(v,'over20'),below3:below,end_lag:mean(v.filter(q=>q.leg===4),'last_abs_lag_deg'),
    clearance:gaps.length?round(Math.min(...gaps)):''};
}
const checkpoints=[],groups=[],directions=[],skills=[],turns=[];
const baseline=csv(prior+'/original/grid-0.csv');
const baseTransfer=csv(prior+'/original/transfer-0.csv');
const matched=(a,b,keys)=>{for(const k of keys)assert.deepEqual(a.map(x=>x[k]),b.map(x=>x[k]),k);};
const assessed=steps.filter(u=>have('eval-'+u+'/result.json'));
for(const u of blocks)assert(assessed.includes(u),'Missing block assessment '+u);
for(const u of steps){
  const identity=sha(root+'/'+actor(u)),meta=read('training/actor-'+u+'.metadata.json');
  assert.equal(meta.task_identity,session.task_identity);
  assert.equal(meta.update,u);
  assert.equal(meta.weight_format,'FTYO5');
  assert.equal(meta.feature_schema,4);
  for(const kind of ['grid','transfer']){
    const name=kind+'-'+u,log=read(name+'.json');
    assert.equal(log.exit,0);assert.equal(log.exeHash,sha(log.exe));assert.equal(log.actor,identity);
    costs[kind]+=log.seconds;
    copy(name+'.json');copy(name+'.csv');
  }
  const g=rows('grid-'+u),a=g.filter(q=>q.request===8),v=rows('transfer-'+u);
  matched(g,baseline,['phase','request','rate']);
  matched(v,baseTransfer,['phase','sequence','sign','initial_lag_deg','leg','request_mm_s','rate_deg_s']);
  assert(g.length===36&&g.every(q=>q.samples===25&&!q.fault&&q.min_gap_mm>0));
  assert.equal(v.length,120);
  const tr=transfer(v);
  checkpoints.push({update:u,grid_pass:sum(g,'motion'),grid_lost:g.filter((q,i)=>baseline[i].motion&&!q.motion).length,
    grid_speed_error:mean(g,'speed_mae'),grid_lag:mean(g,'lag_deg'),grid_in20:sum(g,'within20'),
    grid_motion_and_speed:g.filter(q=>q.motion&&q.speed_mae<=.2*q.request).length,
    fixed_pass:sum(a,'motion'),fixed_lag:mean(a,'lag_deg'),fixed_speed_error:mean(a,'speed_mae'),
    changing_error:tr.speed_error,changing_lag:tr.lag,changing_end_lag:tr.end_lag,changing_over20:tr.over20,
    finished_legs:tr.finished,actor_sha256:identity});
  for(const lag of [-159,-103,0,103,159])groups.push({update:u,initial:lag,...transfer(v.filter(q=>q.initial_lag_deg===lag))});
  groups.push({update:u,initial:'all',...tr});
  for(const rate of [-8,-4,-2,2,4,8])for(const speed of [6,8,12]){
    const q=g.filter(z=>z.rate===rate&&z.request===speed);assert.equal(q.length,2);
    directions.push({update:u,speed,rate,actual_speed:mean(q,'mean_speed'),error:mean(q,'speed_mae'),
      actual_rate:mean(q,'actual_rate'),lag:mean(q,'lag_deg'),passed:sum(q,'motion')});
  }
  if(!assessed.includes(u))continue;
  const skill=read('skills-'+u+'.json'),dir='eval-'+u+'/';
  assert.equal(skill.exit,0);
  assert.equal(sha(skill.arguments[2]),identity);
  costs.skills+=skill.wall_s;
  const q=read(dir+'result.json'),probes=rows(dir+'program-probes');
  const rates=rows(dir+'program-probe-windows').filter(z=>z.case.startsWith('rate_'));
  assert.equal(sum(rates,'motion_pass'),sum(a,'motion'));
  assert.equal(q.global_faults,0);assert.equal(q.optimizer_updates,0);
  const windows=rows(dir+'windows').filter(z=>z.policy==='candidate'&&z.window==='onward_or_final');
  const starts=windows.filter(z=>/^(bent|neutral)/.test(z.case));
  assert.equal(starts.length,8);
  const cases=rows(dir+'cases').filter(z=>z.policy==='candidate');
  for(const angle of [15,30,60,90]){
    const pair=cases.filter(z=>Math.abs(z.target_deg)===angle);
    assert.equal(sum(pair,'main_stroke_v1_passed'),q['candidate_main_'+angle+'_passes']);
    for(const sign of [-1,1]){
      const side=pair.filter(z=>z.target_deg===angle*sign),end=windows.filter(w=>side.some(z=>z.case===w.case));
      assert.equal(side.length,4);
      turns.push({update:u,target_deg:angle*sign,passed:sum(side,'main_stroke_v1_passed'),cases:side.length,
        onward_windows:end.length,projected_mm_s:mean(end,'projected_mm_s'),error_deg:mean(end,'course_error_deg')});
    }
  }
  skills.push({update:u,swim:q.candidate_straight_retention,launch:q.candidate_from_rest_passes,launch_speed:mean(starts,'projected_mm_s'),
    turn15:q.candidate_main_15_passes,turn30:q.candidate_main_30_passes,turn60:q.candidate_main_60_passes,turn90:q.candidate_main_90_passes,
    legacy:q.candidate_turn_passes,fixed_right:sum(a.filter(q=>q.rate<0),'motion'),fixed_left:sum(a.filter(q=>q.rate>0),'motion'),
    alternating:sum(probes.filter(z=>z.case.startsWith('alternating_')),'passed_legs'),
    bank:sum(probes.filter(z=>z.case.startsWith('bank_')),'passed_legs'),
    tilt:Math.max(...cases.map(z=>z.peak_tilt_deg)),depth:Math.max(...cases.map(z=>z.peak_depth_error_mm))});
  copy('skills-'+u+'.json');
  for(const file of ['result.json','program-probes.csv','program-probe-windows.csv','windows.csv','cases.csv'])copy(dir+file);
}

function incident(data,update){
  const hi=data.filter(q=>q.initial_error===120),lo=data.filter(q=>q.initial_error===-120);
  assert(data.length===33&&hi.length===16&&lo.length===16&&data[0].phase===-1&&data.every(q=>q.update===update));
  return {...data[0],positive:mean(hi,'peak_6p4'),negative:mean(lo,'peak_6p4'),
    positive_over20:hi.filter(q=>q.peak_6p4>=20).length,negative_over20:lo.filter(q=>q.peak_6p4>=20).length};
}
const receipt=read('surge/receipt.json');
assert.equal(receipt.optimizer_steps,0);
for(const p of receipt.inputs)assert.equal(sha(p.file).toUpperCase(),p.sha256);
assert(receipt.updates.includes(0)&&receipt.updates.includes(last));
assert.equal(new Set(receipt.updates).size,receipt.updates.length);
costs.surge=receipt.wall_s;
copy('surge/receipt.json');
const incidents=receipt.updates.map(u=>{
  assert(steps.includes(u));
  copy('surge/surge-'+u+'.csv');
  return incident(rows('surge/surge-'+u),u);
});
const parentSurge=incident(csv(prior+'/continuation/feedback-probe/incident/surge-29.csv'),29);
const motorSurge=incident(csv(prior+'/original/surge/surge-0.csv'),0);
if(have('timeline/receipt.json')){
  const second=read('timeline/receipt.json');
  assert.deepEqual(second.updates,receipt.updates);
  assert.equal(sha('tools/pond-flexible-tail-chooser/turn-speed-surge.cpp').toUpperCase(),second.source);
  assert.equal(sha(root+'/../turn-speed-surge-trace.exe').toUpperCase(),second.executable);
  assert(second.optimizer_steps===0);
  costs.timeline=second.wall_s;
  copy('timeline/receipt.json');
  const byTime=incidents.map(q=>{
    const u=q.update;
    assert.equal(sha(root+'/timeline/surge-'+u+'.csv'),sha(root+'/surge/surge-'+u+'.csv'));
    const file='timeline/timeline-'+u+'.csv',ticks=csv(root+'/'+file);
    copy(file);
    assert.equal(ticks.length,125);
    assert(ticks.every((t,i)=>Math.abs(t.elapsed_s-(i+1)*.08)<1e-6&&t.clearance_mm>0));
    assert(Math.abs(ticks[109].speed_mm_s-q.speed_at_1510p4)<1e-6);
    const half=ticks.filter(t=>t.elapsed_s>=.50);
    return {update:u,native_ticks:ticks.length,half_windows:half.length,
      mean_half_mm_s:mean(half,'half_mm_s'),max_half_mm_s:Math.max(...half.map(t=>t.half_mm_s)),
      min_half_mm_s:Math.min(...half.map(t=>t.half_mm_s)),below6:half.filter(t=>t.half_mm_s<6).length,
      within20pct:half.filter(t=>Math.abs(t.half_mm_s-12)<=2.4).length,
      end_error_deg:ticks.at(-1).course_error_deg,net_mm:round(Math.hypot(ticks.at(-1).dx_mm,ticks.at(-1).dz_mm))};
  });
  table('timeline',byTime);
  // Compare instantaneous COM readings at the same 80 ms endpoints. Do not
  // extend either reference curve beyond its last accepted complete decision.
  const old='assets/research-evidence/pond-flexible-tail-surge-stroke-v1';
  const reference=csv(old+'/decisions.csv');
  const frozen=JSON.parse(raw(old+'/receipt.json'));
  for(const f of frozen.inputs)assert.equal(sha(f.file).toUpperCase(),f.sha256.toUpperCase());
  const lines=[['Motor 88','#354b91','6 4'],['Parent +29','#aa500b','2 3'],
    ['Split before PPO','#748190','8 3'],['Split +'+last,'#00766d','']];
  const x=t=>66+87*t,y=v=>302-9*v;
  const chart=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 970 364" width="970" height="364">',
    '<title>Same 12 mm/s turn request across four motor checkpoints</title>',
    '<rect width="970" height="364" fill="#fafbf9"/><g font-family="Segoe UI, Arial, sans-serif" font-size="13" fill="#263d40">',
    '<text x="24" y="29" font-size="20" font-weight="bold">Whole-body speed during the original sharp turn</text>'];
  for(const v of [0,6,12,18,24]){
    chart.push(`<line x1="66" x2="936" y1="${y(v)}" y2="${y(v)}" stroke="${v===12?'#405358':'#d4dfdf'}"/><text text-anchor="end" x="54" y="${y(v)+4}">${v}</text>`);
  }
  for(let i=0;i<=10;i++)chart.push(`<text x="${x(i)}" y="322" text-anchor="middle">${i}</text>`);
  chart.push('<text x="22" y="64">mm/s</text><text x="930" y="184" text-anchor="end">12 mm/s requested</text>',
    '<text x="501" y="349" text-anchor="middle">Seconds after the shared start at 1,501.6 s</text>');
  for(const [i,[name,color,dash]] of lines.entries()){
    const data=i<2?reference.filter(a=>a.motor===(i?29:88)&&a.k>=0).map(a=>[a.t+.08,a.post_speed]):
      rows('timeline/timeline-'+(i===2?0:last)).map(a=>[a.elapsed_s,a.speed_mm_s]);
    const point=data.find(([t])=>Math.abs(t-8.8)<1e-6);
    assert(Math.abs(point[1]-[motorSurge,parentSurge,incidents[0],incidents.at(-1)][i].speed_at_1510p4)<1e-6);
    const style='stroke="'+color+'" stroke-width="'+(i===3?3:2)+'"'+(dash?' stroke-dasharray="'+dash+'"':'');
    const left=108+i*201;
    chart.push(`<line x1="${left}" x2="${left+30}" y1="58" y2="58" ${style}/><text x="${left+39}" y="63">${name}</text>`);
    chart.push('<polyline fill="none" '+style+' points="'+data.map(([t,v])=>x(t).toFixed(2)+','+y(v).toFixed(2)).join(' ')+'"/>');
  }
  chart.push('</g></svg>');
  files.set('incident.svg',Buffer.from(chart.join('\n')));
}
// The verified +29 run has its own incident in the feedback probe, outside the regular scan.
const probe=prior+'/continuation/feedback-probe';
const active=csv(probe+'/probe.csv').find(z=>z.update===29&&z.feedback==='active');
const link=JSON.parse(raw(probe+'/probe.json')).links.find(q=>q.id===29);
assert(!link.muted&&link.source===sha(parent)&&link.scratch===link.source);
for(const key of ['speed_at_1510p4','elapsed_s','fault'])assert.equal(active[key],parentSurge[key]);
const comparison=[];
for(const [suite,data,keys] of [
  ['checkpoints',checkpoints,['grid_pass','grid_speed_error','grid_motion_and_speed','fixed_pass','changing_error',
    'changing_lag','changing_end_lag','changing_over20','finished_legs']],
  ['skills',skills,Object.keys(skills[0]).slice(1)],
  ['surge',incidents,['speed_at_1510p4','elapsed_s','fault','positive','negative','positive_over20','negative_over20']]
]){
  const archive=suite==='surge'?[motorSurge,parentSurge]:csv(prior+'/'+suite+'.csv');
  const m88=archive.find(q=>q.update===0),p29=archive.find(q=>q.update===29);
  for(const row of data)for(const metric of keys){
    const before=p29[metric],after=row[metric];
    comparison.push({suite,update:row.update,metric,motor88:m88[metric],parent29:before,split:after,
      delta_vs_parent:Number.isFinite(before)&&Number.isFinite(after)?round(after-before):''});
  }
}
// An exploratory grid rank only. Neither grid leaders nor full skill tests imply deployment.
const rank=[...checkpoints.slice(1)].sort((a,b)=>b.grid_motion_and_speed-a.grid_motion_and_speed||
  b.grid_pass-a.grid_pass||a.grid_speed_error-b.grid_speed_error||a.update-b.update);
const gridLeader=rank[0].update,paired=rank.find(q=>assessed.includes(q.update)&&receipt.updates.includes(q.update)).update;
const archived=[...new Set([0,last,gridLeader,paired,...assessed,...receipt.updates])].sort((a,b)=>a-b);
for(const u of archived){
  copy(actor(u));copy('training/actor-'+u+'.metadata.json');copy('training/checkpoints/session-'+u+'.bin');
}
table('skills',skills);table('turns',turns);table('checkpoints',checkpoints);table('directions',directions);
table('changing',groups);table('surge',incidents);table('exposure',exp);table('comparison',comparison);
table('learning',updates.map(o=>Object.fromEntries(Object.entries(o).filter(([k])=>!/^p\d+$/.test(k)))));
const result={updates:last,worlds:session.worlds,exposure,commands,maxError:Math.max(...exp.map(q=>q.max_abs)),
  seconds:costs,task_identity:session.task_identity,origin:session.sampling_update_origin,
  parent:{update:29,local_update:13,actor_sha256:sha(parent),session_sha256:sha(handoff)},
  motor88_sha256:sha(motor),split_initial_sha256:sha(root+'/'+actor(0)),
  skills:assessed,surge:receipt.updates,grid_leader:gridLeader,grid_leader_with_skills_and_surge:paired,
  archived,protected:true,adopted:false};
files.set('summary.json',Buffer.from(JSON.stringify(result,null,2)+'\n'));
console.log(result);console.table(skills);console.table(incidents);
if(!process.argv.includes('--check')){
  for(const [name,data] of files){
    const path=out+'/'+name;
    if(fs.existsSync(path))assert(fs.readFileSync(path).equals(data),'Conflicting evidence '+path);
  }
  for(const [name,data] of files){
    const path=out+'/'+name;
    if(fs.existsSync(path))continue;
    fs.mkdirSync(dirname(path),{recursive:true});
    fs.writeFileSync(path,data,{flag:'wx'});
  }
}

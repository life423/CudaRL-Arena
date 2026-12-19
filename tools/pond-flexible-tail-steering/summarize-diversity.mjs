import fs from 'node:fs'; import assert from 'node:assert/strict';
const root='build/flexible-tail/motor-diversity-v1/study'
const csv=file=>{const [h,...a]=fs.readFileSync(file,'utf8').trim().split(/\r?\n/),keys=h.split(',');return a.map(s=>Object.fromEntries(s.split(',').map((v,i)=>[keys[i],v!==''&&Number.isFinite(+v)?+v:v])))}
const avg=a=>a.reduce((s,v)=>s+v,0)/a.length, r=x=>Math.round(x*1000)/1000;
const times=Array.from({length:33},(_,i)=>i).filter(t=>fs.existsSync(root+'/skills-'+t+'.json'));

const take=(a,key)=>r(avg(a.map(q=>q[key]))),sum=(a,key)=>a.reduce((p,c)=>p+c[key],0)
const grid=t=>csv(root+'/grid-'+t+'.csv');

import {createHash} from 'node:crypto';
const out='assets/research-evidence/pond-flexible-tail-motor-diversity-v1';
const read=file=>JSON.parse(fs.readFileSync(root+'/'+file,'utf8'));
const sha=f=>createHash('sha256').update(fs.readFileSync(f)).digest('hex');
function save(file,data){
  fs.mkdirSync(out+'/'+file.slice(0,Math.max(0,file.lastIndexOf('/'))),{recursive:true});
  const dst=out+'/'+file;
  if(fs.existsSync(dst))assert(fs.readFileSync(dst).equals(Buffer.from(data)),dst);
  else fs.writeFileSync(dst,data,{flag:'wx'});
}
function table(file,rows){
  const keys=Object.keys(rows[0]);
  save(file+'.csv',[keys,...rows.map(a=>keys.map(k=>a[k]))].map(a=>a.join(',')).join('\n')+'\n');
}
const copy=file=>save(file,fs.readFileSync(root+'/'+file));
for(const p of read('protected.json'))assert.equal(sha(p.Path).toUpperCase(),p.Hash);
const session=read('training/result.json'),updates=csv(root+'/training/updates.csv');
assert.equal(session.practice,'diverse-requests-v1');
assert.equal(session.updates_completed,32);assert.equal(session.worlds,1024);
assert.equal(session.parent_update,88);assert.equal(updates.length,32);
assert.equal(sha(root+'/training/actor-0.bin'),sha('flexible-tail-preview/live_data/exploration-motor-88.bin'));
assert(read('verification/verification.json').pass&&read('training/fork-equivalence.json').native_worlds_bit_exact);
const blocks=[8,16,24,32];
const exp=blocks.flatMap(u=>{
  for(const kind of ['train','exposure'])assert.equal(read(kind+'-'+u+'.json').exit,0);
  return csv(root+'/exposure-'+u+'.csv');
});
for(const u of updates){
  const group=exp.filter(q=>q.update===u.update);
  assert.equal(sum(group,'count'),65536);
  assert(group.every(q=>q.exact_endpoints===1024&&Math.abs(q.mean_reward-u.reward_mean)<1e-7));
}
const exposure=Object.fromEntries(['count','over30','over60','over90','positive90','over120','over150','zero_signal','changes','speed_changes','rate_changes','reversals','releases','launches'].map(k=>[k,sum(exp,k)]));
assert.equal(exposure.count,session.sampled_actions);
const maxError=Math.max(...exp.map(q=>q.max_abs));
const commands=[-8,-4,-2,0,2,4,8].map(rate=>({rate,decisions:sum(exp.filter(q=>q.rate===rate),'count')}));
const costs={training:blocks.reduce((s,u)=>s+read('train-'+u+'.json').wall_s,0),physics:sum(updates,'physics_gpu_ms')/1000,
 network:sum(updates,'network_gpu_ms')/1000,ppo:sum(updates,'optimization_gpu_ms')/1000,
 verification:read('verify.json').wall_s,reconstruction:blocks.reduce((s,u)=>s+read('exposure-'+u+'.json').seconds,0),
 skills:times.reduce((s,u)=>s+read('skills-'+u+'.json').wall_s,0),transfer:0,grid:0,surge:read('surge/receipt.json').wall_s};
function stats(v){
  const n=sum(v,'samples'),below=sum(v,'below3');
  return {legs:v.length,finished:v.filter(q=>q.status==='complete').length,samples:n,
    speed_error:r(v.reduce((s,q)=>s+q.speed_mae*q.samples,0)/n),
    lag:r(v.reduce((s,q)=>s+q.mean_abs_lag_deg*(q.samples-q.below3),0)/(n-below)),
    over20:sum(v,'over20'),below3:below,end_lag:r(avg(v.filter(q=>q.leg===4).map(q=>q.last_abs_lag_deg))),
    clearance:r(Math.min(...v.map(q=>q.min_gap_mm)))};
}
const checkpoints=[],groups=[],directions=[],skills=[],incidents=[];
const baseline=grid(0);
for(let u=0;u<=32;u++){
  const g=grid(u),a=g.filter(q=>q.request===8),v=csv(root+'/transfer-'+u+'.csv');
  for(const kind of ['grid','transfer']){
    const log=read(kind+'-'+u+'.json');
    assert.equal(log.exit,0);assert.equal(log.actor,sha(root+'/training/actor-'+u+'.bin'));
    costs[kind]+=log.seconds;
  }
  assert(g.length===36&&g.every(q=>q.samples===25&&!q.fault&&q.min_gap_mm>0));
  assert.equal(v.length,120);
  const lost=g.filter((q,i)=>baseline[i].motion&&!q.motion).length;
  const tr=stats(v);
  checkpoints.push({update:u,grid_pass:sum(g,'motion'),grid_lost:lost,grid_speed_error:take(g,'speed_mae'),
     grid_lag:take(g,'lag_deg'),grid_in20:sum(g,'within20'),grid_motion_and_speed:g.filter(q=>q.motion&&q.speed_mae<=.2*q.request).length,
     fixed_pass:sum(a,'motion'),fixed_lag:take(a,'lag_deg'),fixed_speed_error:take(a,'speed_mae'),
     changing_error:tr.speed_error,changing_lag:tr.lag,changing_end_lag:tr.end_lag,changing_over20:tr.over20,finished_legs:tr.finished});
  for(const lag of [-159,-103,0,103,159])groups.push({study:'diverse',update:u,initial:lag,...stats(v.filter(z=>z.initial_lag_deg===lag))});
  groups.push({study:'diverse',update:u,initial:'all',...tr});
  for(const rate of [-8,-4,-2,2,4,8])for(const speed of [6,8,12]){
    const q=g.filter(z=>z.rate===rate&&z.request===speed);assert.equal(q.length,2);
    directions.push({update:u,speed,rate,actual_speed:take(q,'mean_speed'),error:take(q,'speed_mae'),actual_rate:take(q,'actual_rate'),lag:take(q,'lag_deg'),passed:sum(q,'motion')});
  }
  if(!times.includes(u))continue;
  const q=read('eval-'+u+'/result.json'),probes=csv(root+'/eval-'+u+'/program-probes.csv');
  const win=csv(root+'/eval-'+u+'/program-probe-windows.csv'),rates=win.filter(z=>z.case.startsWith('rate_'));
  assert.equal(sum(rates,'motion_pass'),sum(a,'motion'));assert.equal(q.global_faults,0);
  const starts=csv(root+'/eval-'+u+'/windows.csv').filter(z=>z.policy==='candidate'&&/^(bent|neutral)/.test(z.case)&&z.window==='onward_or_final');
  assert.equal(starts.length,8);
  const cases=csv(root+'/eval-'+u+'/cases.csv').filter(z=>z.policy==='candidate');
  skills.push({update:u,swim:q.candidate_straight_retention,launch:q.candidate_from_rest_passes,launch_speed:take(starts,'projected_mm_s'),
     turn15:q.candidate_main_15_passes,turn30:q.candidate_main_30_passes,turn60:q.candidate_main_60_passes,turn90:q.candidate_main_90_passes,
     legacy:q.candidate_turn_passes,fixed_right:sum(a.filter(q=>q.rate<0),'motion'),fixed_left:sum(a.filter(q=>q.rate>0),'motion'),
     alternating:sum(probes.filter(z=>z.case.startsWith('alternating_')),'passed_legs'),
     bank:sum(probes.filter(z=>z.case.startsWith('bank_')),'passed_legs'),tilt:Math.max(...cases.map(z=>z.peak_tilt_deg)),
     depth:Math.max(...cases.map(z=>z.peak_depth_error_mm))});
}
for(const u of [8,16]){
 const receipt=read('prior-'+u+'.json');assert.equal(receipt.actor,sha(receipt.args[1]));
 assert.equal(read('transfer-0.json').exeHash,receipt.exeHash);
 groups.push({study:'previous',update:u,initial:'all',...stats(csv(root+'/prior-'+u+'.csv'))});
}
for(const u of read('surge/receipt.json').updates){
 const s=csv(root+'/surge/surge-'+u+'.csv'),hi=s.filter(q=>q.initial_error===120),lo=s.filter(q=>q.initial_error===-120);
 assert(s.length===33&&hi.length===16&&lo.length===16);
 incidents.push({...s[0],positive:take(hi,'peak_6p4'),negative:take(lo,'peak_6p4'),positive_over20:hi.filter(q=>q.peak_6p4>=20).length});
}
table('skills',skills);table('checkpoints',checkpoints);table('directions',directions);table('changing',groups);
table('surge',incidents);table('exposure',exp);
table('learning',updates.map(o=>Object.fromEntries(Object.entries(o).filter(([k])=>!/^p\d+$/.test(k)))));
const result={exposure,maxError,commands,seconds:costs,protected:true,adopted:false};
save('summary.json',JSON.stringify(result,null,2)+'\n');
for(const f of ['training/fork-equivalence.json','verification/verification.json','training/result.json','protected.json','surge/receipt.json'])copy(f);
for(const u of [4,32]){
 copy('training/actor-'+u+'.bin');copy('training/checkpoints/session-'+u+'.bin');copy('training/actor-'+u+'.metadata.json');
}
for(const u of [0,4,16,32]){copy('transfer-'+u+'.csv');copy('grid-'+u+'.csv');}
console.log(result);console.table(skills);

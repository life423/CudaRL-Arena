import fs from 'node:fs'; import assert from 'node:assert/strict';
const root='build/flexible-tail/turn-speed-v1/study'
const csv=file=>{const [h,...a]=fs.readFileSync(file,'utf8').trim().split(/\r?\n/),keys=h.split(',');return a.map(s=>Object.fromEntries(s.split(',').map((v,i)=>[keys[i],v!==''&&Number.isFinite(+v)?+v:v])))}
const avg=a=>a.reduce((s,v)=>s+v,0)/a.length, r=x=>Math.round(x*1000)/1000;
const times=Array.from({length:17},(_,i)=>i).filter(t=>fs.existsSync(root+'/skills-'+t+'.json'));

const take=(a,key)=>r(avg(a.map(q=>q[key]))),sum=(a,key)=>a.reduce((p,c)=>p+c[key],0)
const grid=t=>csv(root+'/grid-'+t+'.csv');
const ep=[8,16].flatMap(n=>csv(root+'/exposure-'+n+'.csv'));
const summary=a=>['count','over30','over60','over90','over120','over150','positive90','zero_signal'].map(k=>sum(a,k)).concat(r(Math.max(...a.map(q=>q.max_abs))));
import { createHash } from 'node:crypto';
const out='assets/research-evidence/pond-flexible-tail-turn-speed-v1';
const read=file=>JSON.parse(fs.readFileSync(root+'/'+file,'utf8'));
const hash=f=>createHash('sha256').update(fs.readFileSync(f)).digest('hex').toUpperCase();
const save=(file,buf)=>{
 const path=out+'/'+file;fs.mkdirSync(out,{recursive:true});
 if(fs.existsSync(path))assert(fs.readFileSync(path).equals(Buffer.from(buf)),path);
 else fs.writeFileSync(path,buf,{flag:'wx'});
};
const table=(name,rows)=>save(name,[Object.keys(rows[0]),...rows.map(q=>Object.values(q))].map(q=>q.join(',')).join('\n')+'\n');
const copy=file=>save(file,fs.readFileSync(root+'/'+file));
for(const p of read('protected.json'))assert.equal(hash(p.Path),p.Hash);
assert.equal(hash(root+'/training/actor-0.bin'),hash('flexible-tail-preview/live_data/exploration-motor-88.bin'));
assert(read('verification/verification.json').pass);
assert(read('training/fork-equivalence.json').native_worlds_bit_exact);
const training=read('training/result.json'),records=csv(root+'/training/updates.csv');
assert.equal(training.parent_update,88);assert.equal(training.worlds,1024);assert.equal(training.updates_completed,16);
assert.equal(training.sampled_actions,sum(ep,'count'));assert.equal(times.length,17);
for(const u of [8,16]){
 assert.equal(read('exposure-'+u+'.json').exit,0);
 assert.equal(read('train-'+u+'.json').exit,0);
}
for(const e of ep){
 assert.equal(e.exact_endpoints,1024);
 assert(Math.abs(e.mean_reward-records[e.update-1].reward_mean)<1e-7);
}
for(const u of records){
 assert.equal(sum(ep.filter(e=>e.update===u.update),'count'),65536);
}
const curves=[],tests=[],levels=[],surge=[];
for(const t of times){
 const g=grid(t),base=grid(0),rate=g.filter(q=>q.request===8);
 const path=root+'/eval-'+t+'/';
 const a=read('eval-'+t+'/result.json');
 const cases=csv(path+'cases.csv').filter(v=>v.policy==='candidate');
 const windows=csv(path+'windows.csv').filter(v=>v.policy==='candidate');
 const pro=csv(path+'program-probe-windows.csv');
 const raw=csv(path+'program-probe-controls.csv');
 const probes=csv(path+'program-probes.csv');
 assert.equal(a.global_faults,0);assert.equal(a.optimizer_updates,0);
 assert.equal(read('skills-'+t+'.json').exit,0);
 assert.equal(read('grid-'+t+'.json').actor.toUpperCase(),hash(root+'/training/actor-'+t+'.bin'));
 assert.equal(g.length,36);assert(g.every(z=>z.samples===25&&z.fault===0&&z.min_gap_mm>0));
 for(const z of rate){
   const key='rate_'+z.rate+'_phase_'+z.phase, row=pro.find(v=>v.case===key);
   assert.equal(row.motion_pass,z.motion);
   assert(Math.abs(row.error_deg-z.lag_deg)<.00001);
   const sub=raw.filter(v=>v.case===key&&v.control>650&&v.control<=750);
   assert.equal(sub.length,25);
   assert(Math.abs(avg(sub.map(v=>Math.abs(v.whole_beat_speed_mm_s-8)))-z.speed_mae)<.00001);
 }
 const launch=windows.filter(v=>/^(bent_|neutral_)/.test(v.case)&&v.window==='onward_or_final');
 const alt=probes.filter(q=>q.case.startsWith('alternating_'));
 const rateLoss=base.filter((q,i)=>q.motion&&!g[i].motion).length;
 const retention=cases.filter(q=>q.kind==='turn'&&Math.abs(q.target_deg)<=30&&q.main_stroke_v1_passed);
 const pass=a.candidate_straight_retention===12&&a.candidate_from_rest_passes===8&&retention.length===16&&rateLoss===0;
 curves.push({update:t,straight:a.candidate_straight_retention,from_rest:a.candidate_from_rest_passes,
   late_launch_projected:take(launch,'projected_mm_s'),turn15:a.candidate_main_15_passes,turn30:a.candidate_main_30_passes,
   turn60:a.candidate_main_60_passes,turn90:a.candidate_main_90_passes,legacy:a.candidate_turn_passes,
   rate8mm:sum(rate,'motion'),lag8mm:take(rate,'lag_deg'),speed_mae8mm:take(rate,'speed_mae'),
   rateGrid:sum(g,'motion'),lostGrid:rateLoss,maeGrid:take(g,'speed_mae'),within20of900:sum(g,'within20'),
   within_and_motion:g.filter(q=>q.motion&&q.speed_mae<=.2*q.request).length,alternating:sum(alt,'passed_legs'),
   bank:sum(probes.filter(q=>q.case.startsWith('bank_')),'passed_legs'),retains_main_keys:+pass,
   peak_tilt:Math.max(...cases.map(v=>v.peak_tilt_deg)),max_depth:Math.max(...cases.map(v=>v.peak_depth_error_mm))});
 for(const j of [6,8,12])for(const d of [-1,1]){
  const v=g.filter(q=>q.request===j&&Math.sign(q.rate)===d);
  levels.push({update:t,request:j,side:d===-1?'right':'left',mae:take(v,'speed_mae'),mean_speed:take(v,'mean_speed'),
    lag:take(v,'lag_deg'),motion:sum(v,'motion'),within20of150:sum(v,'within20')});
 }
 for(const v of g)tests.push({update:t,...v});
 if([0,2,11,16].includes(t)){
  const rows=csv(root+'/surge/surge-'+t+'.csv');assert.equal(rows.length,33);
  const inc=rows[0],positive=rows.filter(v=>v.initial_error===120);
  surge.push({update:t,peak:inc.peak_6p4,reading:inc.speed_at_1510p4,elapsed:inc.elapsed_s,fault:inc.fault,
    plus120_peak:take(positive,'peak_6p4'),plus120_over20:positive.filter(q=>q.peak_6p4>=20).length});
 }
}
assert.equal(curves.filter(v=>v.update&&v.retains_main_keys).length,1);
assert.equal(curves.find(v=>v.update&&v.retains_main_keys).update,2);
assert.equal(surge[0].elapsed,9.395);
table('checkpoints.csv',curves);
table('speed-by-direction.csv',levels);
table('rate-grid.csv',tests);
table('surge.csv',surge);
table('exposure.csv',ep);
table('learning.csv',records.map(o=>Object.fromEntries(Object.entries(o).filter(([k])=>!/^p\d+$/.test(k)))));
for(const file of ['verification/verification.json','training/fork-equivalence.json','training/result.json','training/actor-2.bin','training/actor-2.metadata.json','training/checkpoints/session-2.bin','training/actor-16.bin','training/checkpoints/session-16.bin','protected.json','train-8.json','train-16.json','surge/receipt.json']){
 fs.mkdirSync(out+'/'+file.slice(0,Math.max(0,file.lastIndexOf('/'))),{recursive:true});copy(file);
}
const totals={target:training.target_updates,actual:training.updates_completed,parent:88,transitions:training.sampled_actions,
    selection:'Post-hoc research candidate +2 only. No deployment.',stop:'Update 16 failed two launches from rest',
    seconds:{training:read('train-8.json').wall_s+read('train-16.json').wall_s,verify:read('verify.json').wall_s,
    gpuPhysics:sum(records,'physics_gpu_ms')/1000,gpuNet:sum(records,'network_gpu_ms')/1000,gpuPPO:sum(records,'optimization_gpu_ms')/1000,
    routineSkills:[0,8,16].reduce((s,u)=>s+read('skills-'+u+'.json').wall_s,0),extraSkills:times.filter(t=>t%8).reduce((s,u)=>s+read('skills-'+u+'.json').wall_s,0),
    grid:times.reduce((s,u)=>s+read('grid-'+u+'.json').seconds,0),surge:read('surge/receipt.json').wall_s,
    replay:read('exposure-8.json').seconds+read('exposure-16.json').seconds},
    trajectoryEndpoints:training.worlds*training.updates_completed,over60:sum(ep,'over60'),over90:sum(ep,'over90'),
    maxObserved:Math.max(...ep.map(v=>v.max_abs)),zero_signal:sum(ep,'zero_signal'),protected:true};
save('summary.json',JSON.stringify(totals,null,2)+'\n');
console.log(totals);

import fs from 'node:fs'
import assert from 'node:assert/strict'
const base='assets/research-evidence/pond-flexible-tail-directional-inputs-v1', prior='assets/research-evidence/pond-flexible-tail-wrap-causality-v1';
function read(file) {
 const [head,...rows]=fs.readFileSync(file,'utf8').trim().split(/\r?\n/), keys=head.split(',');
 return rows.map(line=>Object.fromEntries(line.split(',').map((v,i)=>[keys[i],Number.isFinite(+v)?+v:v])));
}
const parts=fs.readdirSync(base).filter(p=>fs.existsSync(base+'/'+p+'/receipt.json')).sort()
const loadFiles=kind=>parts.flatMap(p=>fs.readdirSync(base+'/'+p).filter(name=>name.startsWith(kind+'-')&&name.endsWith('.csv')).flatMap(name=>read(base+'/'+p+'/'+name)));
const data=loadFiles('batch'),traces=loadFiles('trace')
const mat=data.filter(r=>r.heads===7&&r.mute<0),sw=mat.filter(r=>r.bin>=0),event=mat.filter(r=>r.bin<0)
const sum=v=>v.reduce((a,b)=>a+b,0),avg=v=>sum(v)/v.length,rd=x=>Math.round(x*1000)/1000;
const stats=a=>({n:a.length,power:rd(avg(a.map(v=>v.power_2s))),avgPeak:rd(avg(a.map(v=>v.peak_half))),high:a.filter(v=>v.peak_half>=20).length,sustain:a.filter(v=>v.longest_n>=14).length});

const prev=read(prior+'/controls/southwest.csv').filter(r=>Math.abs(r.angle)===120),old=read(prior+'/replay/recorded-1.csv').filter(r=>r.arm==='native'||r.arm==='sign')
const cmp={SW:[],incident:[]}
for(const r of traces){
 const real=r.bin<0;
 const a=real?old.find(v=>v.arm===(r.mask===31?'native':'sign')&&v.k===r.k):
   prev.find(v=>v.dir===r.dir&&v.bin===r.bin&&v.k===r.k&&v.angle===(r.mask===127?120:-120));
 assert(a);
 if(real){
  cmp.incident.push(Math.max(Math.abs(a.before-r.before),Math.abs(a.after-r.after),Math.abs(a.target-r.target),Math.abs(a.work_nJ-r.work)));
 }else{
  const b=prev.find(v=>v.dir===r.dir&&v.bin===r.bin&&v.k===r.k+1&&v.angle===a.angle);
  cmp.SW.push(Math.max(Math.abs(a.speed-r.before),Math.abs(b.speed-r.after),Math.abs(b.half-r.half)));
 }
}

function apportioned(a,n,key){
 // Full factorial attribution from negative to positive, averaging all input orders.
 const v=Array.from({length:2**n},(_,m)=>avg(a.filter(r=>r.mask===m).map(r=>r[key])));
 const fact=[1,1,2,6,24,120,720,5040];
 const phi=[];
 for(let j=0;j<n;j++){
  const bit=1<<j;
  let val=0;
  for(let m=0;m<v.length;m++)if(!(m&bit)){
    const k=m.toString(2).replaceAll('0','').length;
    val+=(v[m+bit]-v[m])*fact[k]*fact[n-1-k]/fact[n];
  }
  phi.push(val);
 }
 assert(Math.abs(sum(phi)-(v.at(-1)-v[0]))<1e-7);
 return phi.map(rd);
}
const sw2=read(base+'/part-6/sw.csv');
const hist=new Map(read(prior+'/controls/southwest.csv').filter(r=>r.bin<0).map(r=>[r.control,r]));
const swError=Math.max(...sw2.filter(r=>r.mute===-1).map(r=>Math.abs(r.half-hist.get(r.control+4).half)));
const appendix=sw2.filter(r=>r.control===6000).map(a=>{
 const rows=sw2.filter(r=>r.mute===a.mute&&r.outputs===a.outputs);
 assert.equal(rows.length,130);
 return {mute:a.mute,heads:a.outputs,peak:rd(Math.max(...rows.map(r=>r.half))),high:rows.filter(r=>r.half>=20).length,
    speed127p28:rd(rows.find(r=>r.control===6360).half),endError:rd(rows.at(-1).error)};
});

import {createHash} from 'node:crypto';
const hash=path=>createHash('sha256').update(fs.readFileSync(path)).digest('hex').toUpperCase();
const receipts=parts.map((p,i)=>{
 const r=JSON.parse(fs.readFileSync(base+'/'+p+'/receipt.json','utf8').replace(/^\uFEFF/,''));
 assert.equal(r.batch,i);assert.equal(r.optimizer_steps,0);assert(r.wall_s<20);
 assert.equal(hash('tools/pond-flexible-tail-chooser/directional-'+(i===6?'sw':'inputs')+'.cpp'),r.source);
 for(const pin of r.inputs)assert.equal(hash(pin.file),pin.sha256);
 return r;
});
assert.equal(parts.length,7);
assert.equal(new Set(receipts.slice(0,6).map(r=>r.executable)).size,1);
assert.equal(sw.length,2048);assert.equal(event.length,32);
assert.equal(data.length,2811);assert.equal(sw2.length,2080);
assert.equal(new Set(data.map(r=>[r.bin,r.dir,r.mask,r.mute,r.heads].join('/'))).size,data.length);
assert(data.every(v=>v.native_steps===5120&&!v.fault&&Number.isFinite(v.power_2s)&&Number.isFinite(v.peak_half)));
assert(cmp.SW.length===2560&&Math.max(...cmp.SW)<.000002);
assert(cmp.incident.length===160&&Math.max(...cmp.incident)<.000001);
assert(swError<.000001);
const labels=['0 course clipped','4 course wide','8 course x speed','9 course x cos(2 phase)','10 course x sin(2 phase)','1 facing','11-12 squared course x phase'];
const byPhase=[],tests=[],attribution=[];
for(const [group,dir] of [['incident',-1],['right',-1],['left',1],['pooled',0]]){
 const real=group==='incident';
 const rows=data.filter(r=>real?r.bin===-1:r.bin>=0&&(!dir||r.dir===dir));
 const factorial=rows.filter(r=>r.mute===-1&&r.heads===7);
 const n=real?5:7,plus=(1<<n)-1;
 const speed=apportioned(factorial,n,'peak_half'),power=apportioned(factorial,n,'power_2s');
 for(let j=0;j<n;j++)attribution.push({group,signal:labels[j],speed:speed[j],power:power[j]});
 function add(label,a){
   assert.equal(a.length,real?1:dir?8:16);
   tests.push({group,condition:label,...stats(a)});
 }
 for(const [k,mask] of Object.entries({native:plus,opposite:0,only9:8,only8:4,only0:1,pair89:12,pair09:9}))
    add(k,factorial.filter(v=>v.mask===mask));
 for(let i=0;i<n;i++)add('swap '+labels[i],factorial.filter(v=>v.mask===plus-(1<<i)));
 for(const j of [0,1,2,3,4,7,8,9,10,11,12,14,101])add(j===101?'flip 14':'mute '+j,rows.filter(v=>v.mute===j));
 for(let h=1;h<7;h++)add('swap 9 to outputs '+h,rows.filter(v=>v.mask===plus-8&&v.heads===h));
 if(!real&&dir)for(let bin=0;bin<8;bin++){
   const hit=(mask,mute=-1,heads=7)=>rows.find(r=>r.bin===bin&&r.mask===mask&&r.mute===mute&&r.heads===heads);
   const ref=hit(127);
   assert.equal(ref.control,prev.find(p=>p.bin===bin&&p.k===0).control);
   byPhase.push({group,bin,phase_deg:rd(ref.phase),native:rd(ref.peak_half),mute9:rd(hit(127,9).peak_half),swap9:rd(hit(119).peak_half),
    swap9_amplitude_only:rd(hit(119,-1,2).peak_half),swap9_trim_only:rd(hit(119,-1,1).peak_half),
    swap9_phase_only:rd(hit(119,-1,4).peak_half),only9:rd(hit(8).peak_half),only8:rd(hit(4).peak_half),pair89:rd(hit(12).peak_half),
    native_uW:rd(ref.power_2s),mute9_uW:rd(hit(127,9).power_2s)});
 }
}
const summary={n:data.length+appendix.length,wall:rd(sum(receipts.map(r=>r.wall_s))),parts:receipts.map(r=>r.wall_s),
 checks:{maxSpeedDifference:Math.max(...cmp.SW),maxRecordedDifference:Math.max(...cmp.incident),swError},
 positive9:stats(sw.filter(r=>r.mask&8)),negative9:stats(sw.filter(r=>!(r.mask&8))),attribution};
function save(name,content){
 const path=base+'/'+name;
 if(fs.existsSync(path))assert.equal(fs.readFileSync(path,'utf8').replaceAll('\r',''),content+'\n');
 else fs.writeFileSync(path,content+'\n',{flag:'wx'});
}
for(const [name,rows] of Object.entries({tests,byPhase,appendix,attribution}))
 save(name+'.csv',[Object.keys(rows[0]),...rows.map(r=>Object.values(r))].map(fields=>fields.join(',')).join('\n'));
save('summary.json',JSON.stringify(summary,null,2));
console.log('Verified',summary.n,'trials in',summary.wall,'s',summary.checks);
console.table(tests.filter(r=>r.group==='pooled'&&['native','mute 9','swap 9 to outputs 2','pair89','only9','only8'].includes(r.condition)));

import fs from 'node:fs';
import {createHash} from 'node:crypto';
import {gzipSync,gunzipSync} from 'node:zlib';
import assert from 'node:assert/strict';
const base='build/flexible-tail/surge-stroke-v1';
const dir=base+'/'+(process.argv[2]||'trace');
const out=process.argv[3]||'assets/research-evidence/pond-flexible-tail-surge-stroke-v1';
const read=f=>JSON.parse(fs.readFileSync(f,'utf8'));
const csv=file=>{const [h,...a]=fs.readFileSync(file,'utf8').trim().split(/\r?\n/),keys=h.split(',');return a.map(s=>Object.fromEntries(s.split(',').map((v,i)=>[keys[i],v!==''&&Number.isFinite(+v)?+v:v])))};
const d=csv(dir+'/decisions.csv'),p=csv(dir+'/substeps.csv'),b=csv(dir+'/branches.csv');
const avg=(rows,fn)=>rows.reduce((s,a)=>s+(typeof fn==='string'?a[fn]:fn(a)),0)/rows.length;
const span=(rows,k)=>Math.max(...rows.map(x=>x[k]))-Math.min(...rows.map(x=>x[k]));
const r=x=>Math.round(x*10000)/10000;
function cycles(motor,key){
  let dir=0,lo=null,hi=null,prev=null; const records=[];
  const samples=p.filter(a=>a.motor===motor);
  for(const a of samples){
    if(lo===null||a[key]<lo[key])lo=a;
    if(hi===null||a[key]>hi[key])hi=a;
    if(!dir){
      if(a[key]-lo[key]>=.1){dir=1;hi=a;}
      else if(hi[key]-a[key]>=.1){dir=-1;lo=a;}
    }else if(dir>0){
      if(hi[key]-a[key]>=.1){dir=-1;lo=a;}
    }else if(a[key]-lo[key]>=.1){
      if(prev){
        const rows=samples.slice(prev.sample-samples[0].sample,lo.sample-samples[0].sample+1);
        const period=(lo.sample-prev.sample)/800;
        records.push({motor,key,start:prev.t,end:lo.t,period,hz:r(1/period),swing:r(hi[key]-Math.min(prev[key],lo[key])),tip_mm:r(span(rows,'tip_mm')),power:r(avg(rows.slice(1),'work_nJ')*.8),speed:r(avg(rows,'speed_mm_s'))});
      }
      prev=lo;dir=1;hi=a;
    }
  }
  return records;
}
const sha=file=>createHash('sha256').update(fs.readFileSync(file)).digest('hex').toUpperCase();
const receipt=read(dir+'.json');
assert.equal(receipt.exit,0); assert(!receipt.timeout&&receipt.optimizer_steps===0);
for(const input of receipt.inputs)assert.equal(sha(input.file),input.sha256.toUpperCase());
assert.equal(sha('tools/pond-flexible-tail-chooser/surge-stroke.cpp'),receipt.source);
assert.equal(sha(base+'/surge-stroke.exe'),receipt.executable);
assert.equal(b.length,34);assert(new Set(b.map(a=>[a.motor,a.case,a.start].join('/'))).size===34);
assert(b.every(a=>a.n===80&&[0,2].includes(a.stop)&&a.elapsed>8.8));
const archive=csv('assets/research-evidence/pond-flexible-tail-speed-surge-v1/readout/actual.csv');
const matched=d.filter(a=>a.motor===88);
for(const a of matched){
  const z=archive.find(v=>v.control===75080+4*a.k);assert(z&&z.action===10&&z.speed_request===12);
  for(const [k,ref] of [['speed','inst_speed'],['beat','beat_speed'],['post_speed','next_speed'],['phase_scale','phase_factor'],['amplitude','amplitude'],['target','target']])
    assert(Math.abs(a[k]-z[ref])<2e-6,k+' at '+a.k);
}
const close=(a,b,tol=1e-6)=>assert(Math.abs(a-b)<tol,a+' vs '+b);
const z29=csv('assets/research-evidence/pond-flexible-tail-motor-speed-error-v1/continuation/feedback-probe/probe.csv');
for(const a of z29.filter(a=>a.update===29)){
  const z=b.find(v=>v.motor===29&&v.start===0&&v.case===(a.feedback==='active'?'normal':'no17_all'));
  close(z.speed_8p8,a.speed_at_1510p4);close(z.elapsed,a.elapsed_s);assert.equal(z.stop,a.fault);
}
const beats=[],summary=[],sensitivity=[],timing=[];
for(const motor of [88,29]){
  const rows=d.filter(a=>a.motor===motor),post=rows.filter(a=>a.k>=0);
  const steps=p.filter(a=>a.motor===motor);
  const whole=b.find(a=>a.motor===motor&&a.case==='normal');
  close(steps.at(-1).t,whole.elapsed);
  assert(steps.every((s,i)=>s.sample===steps[0].sample+i));
  assert(rows.every((s,i)=>s.k===rows[0].k+i));
  const above=post.find(a=>a.beat>12&&a.fresh);
  const actual=post.find(a=>a.speed>12);
  const x=post.filter(a=>a.k>=above.k);
  assert(x.every(a=>a.fresh&&a.beat>12));
  if(motor===29)for(const a of post)close(a.fresh?(a.beat-12)/8:0,a.x17);
  for(const a of rows){
    const i=a.k*64+1-steps[0].sample,sub=steps.slice(i,i+64);
    assert(sub.length===64);close(avg(sub,'work_nJ')*64,a.work_nJ);
  }
  const at=k=>post.find(a=>a.k===k);
  const first=steps.find(a=>a.t>=0&&a.speed_mm_s>12);
  timing.push({motor,instant_cross:first.t,decision_cross:actual.t,actual:actual.speed,sensed:actual.beat,
      sensed_cross:above.t,sensed_when_crossed:above.beat,actual_when_sensed:above.speed,
      stale_s:post.filter(a=>!a.fresh).map(a=>a.t).join("|"),overspeed_decisions:x.length,above_12_all_fresh:true,torque_limit_steps:post.reduce((s,a)=>s+a.at_limit,0),
      peak_torque_uNm:Math.max(...post.map(a=>a.torque_peak_uNm)),late_mean_course_rate:r(-8+(at(30).course-at(110).course)/6.4)});
  const root=cycles(motor,'root'),passive=cycles(motor,'passive');
  beats.push(...root,...passive);
  for(const [window,k0,k1] of [['rise',0,30],['sustained',30,110]]){
    const a=post.filter(a=>a.k>=k0&&a.k<k1);
    const c=root.filter(v=>v.start>=k0*.08&&v.end<=k1*.08);
    assert.equal(c.length,k0?7:2);
    const row={motor,window,from_s:k0*.08,to_s:k1*.08,ticks:a.length,cycles:c.length,
      root_swing_rad:r(avg(c,'swing')),tip_sweep_mm:r(avg(c,'tip_mm')),root_hz:r(1/avg(c,'period')),
      power_uW:r(avg(a,'work_nJ')/80),gain:r(avg(a,'amplitude')),phase_scale:r(avg(a,'phase_scale')),
      speed_before:at(k0).speed,speed_after:at(k1).speed,beat_after:at(k1).beat};
    close(row.power_uW,k0?whole.power_late_uW:whole.power_first_2p4_uW,.00006);
    summary.push(row);
    for(const [group,t] of [['all',a],['negative9',a.filter(v=>v.x9<0)],['nonnegative9',a.filter(v=>v.x9>=0)]]){
      sensitivity.push({motor,window,group,n:t.length,mean_gain:r(avg(t,'amplitude')),above_1p9:t.filter(v=>v.amplitude>1.9).length,
        power_uW:r(avg(t,'work_nJ')/80),mean_absolute_gain_delta_9:r(avg(t,v=>Math.abs(v.amplitude-v.minus9_amp))),
        mean_absolute_gain_delta_8:r(avg(t,v=>Math.abs(v.amplitude-v.minus8_amp))),
        mean_absolute_gain_delta_17:motor===29?r(avg(t,v=>Math.abs(v.amplitude-v.minus17_amp))):'',
        gain_down_for_extra_1_mm_s:motor===29?t.filter(v=>v.plus1_amp<v.amplitude).length:''});
    }
  }
}
const results={time_origin_s:1501.6,decision_s:.08,substep_s:.00125,matched_motor88:matched.length,
  diagnostic_branches:b.length-2,seconds:receipt.elapsed_s,optimizer_steps:0,summary,timing,sensitivity};
function save(file,data){
  fs.mkdirSync(out,{recursive:true});
  const target=out+'/'+file;
  if(fs.existsSync(target))assert(fs.readFileSync(target).equals(Buffer.from(data)),target);
  else fs.writeFileSync(target,data,{flag:'wx'});
}
function table(file,rows){
  const keys=Object.keys(rows[0]);
  save(file,[keys.join(','),...rows.map(row=>keys.map(k=>row[k]).join(','))].join('\n')+'\n');
}
table('beats.csv',beats);table('windows.csv',summary);table('sensitivity.csv',sensitivity);table('timing.csv',timing);
save('receipt.json',fs.readFileSync(dir+'.json'));
const raw=fs.readFileSync(dir+'/substeps.csv');
save('substeps.csv.gz',gzipSync(raw,{level:9}));
assert(gunzipSync(fs.readFileSync(out+'/substeps.csv.gz')).equals(raw));
for(const f of ['branches.csv','decisions.csv'])save(f,fs.readFileSync(dir+'/'+f));
save('summary.json',JSON.stringify({...results,substeps_sha256:sha(dir+'/substeps.csv')},null,2)+'\n');
console.log(summary,timing);
// Shared axes use the same physical timestamps for both motors. Only the
// plotted substep trace is decimated. Statistics use every accepted sample.
const x=t=>80+t*100;
const svg=[`<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1060 675" width="1060" height="675" role="img" aria-labelledby="title desc">
<title id="title">The speed signal catches up, but the wide tail stroke continues</title>
<desc id="desc">Whole-body speed, side-to-side tail movement and power in the frozen replay. Both motors overshoot 12 millimeters per second. Candidate 29 reads the overspeed by 1.2 seconds, then sustains a wide stroke.</desc>
<rect width="1060" height="675" fill="#f9faf8"/>
<g font-family="Segoe UI, Arial, sans-serif" fill="#143035">
<text x="32" y="40" font-size="25" font-weight="700">The speed signal catches up. The wide stroke continues.</text>
<text x="32" y="69" font-size="15">Frozen replay from 1,501.6 s    /    12 mm/s requested    /    Right turn at 8°/s requested</text>`];
const label=(x,y,text,size=13,anchor='start',color='#344950',weight=400)=>svg.push(`<text x="${x}" y="${y}" font-size="${size}" font-weight="${weight}" text-anchor="${anchor}" fill="${color}">${text}</text>`);
const line=(a,b,c,d,col,w=1,dash='')=>svg.push(`<line x1="${a}" y1="${b}" x2="${c}" y2="${d}" stroke="${col}" stroke-width="${w}" stroke-dasharray="${dash}"/>`);
const teal='#00776f', blue='#36559c', ochre='#ae4c15';
for(const [left,col,dash,name] of [[80,blue,'6 4','Motor 88'],[235,teal,'','Candidate +29'],[421,ochre,'3 3','Speed sensed by +29']]){
  line(left,99,left+32,99,col,2.6,dash);label(left+40,104,name,14);
}
function panel(name,top,h,min,max,ticks){
  const py=v=>top+(max-v)/(max-min)*h;
  label(80,top-13,name,15,'start','#143035',650);
  svg.push(`<rect x="80" y="${top}" width="240" height="${h}" fill="#e6ecef"/>`);
  for(const tick of ticks){
    line(80,py(tick),1020,py(tick),tick===12?'#505f64':'#cbd5d6',1,tick===12?'4 4':'');
    label(66,py(tick)+5,tick,13,'end');
  }
  for(let i=0;i<=9;i++)line(x(i),top,x(i),top+h,'#dae1e1',.7);
  line(x(2.4),top,x(2.4),top+h,'#93a6ac',1.3,'3 3');
  return py;
}
function plot(rows,y,fn,col,dash,w=1.9){
  const data=rows.map(q=>x(q.t).toFixed(2)+','+y(fn(q)).toFixed(2)).join(' ');
  svg.push(`<polyline fill="none" stroke="${col}" stroke-width="${w}" stroke-dasharray="${dash}" stroke-linejoin="round" points="${data}"/>`);
}
const speedY=panel('Whole-body speed (mm/s)',152,133,0,28,[0,6,12,18,24]);
const swayY=panel('Tail tip relative to the body (mm)',330,109,-56,56,[-40,0,40]);
const powerRows=d.filter(q=>q.k>=0);
const powerY=panel('Net power at the tail root (µW per 80 ms interval)',488,103,Math.min(-2,Math.floor(Math.min(...powerRows.map(a=>a.work_nJ/80)))),Math.max(12,Math.ceil(Math.max(...powerRows.map(a=>a.work_nJ/80)))),[0,5,10]);
for(const [m,col,dash] of [[88,blue,'6 4'],[29,teal,'']]){
  const samples=p.filter(q=>q.motor===m&&q.sample>0&&q.sample%4===0);
  plot(samples,speedY,q=>q.speed_mm_s,col,dash);
  plot(samples,swayY,q=>q.tip_mm,col,dash);
  plot(powerRows.filter(q=>q.motor===m).map(q=>({...q,t:q.t+.04})),powerY,q=>q.work_nJ/80,col,dash,1.55);
}
plot(powerRows.filter(q=>q.motor===29&&q.fresh),speedY,q=>q.beat,ochre,'3 3',2.5);
svg.push(`<circle cx="200" cy="${speedY(12)}" r="4.5" fill="${ochre}"/>`);
line(200,speedY(12)+6,233,258,ochre);label(240,263,'+29 detects overspeed at 1.20 s',14,'start',ochre,600);
label(995,speedY(12)-7,'12 mm/s target',13,'end');
for(let i=0;i<=9;i++)label(x(i),613,i,13,'middle');
label(550,638,'Seconds after the shared start',14,'middle');
label(80,660,'Shading marks the first 2.4 s. Each trace ends at its own protective stop.',13);
svg.push('</g></svg>');
save('stroke.svg',svg.join('\n'));

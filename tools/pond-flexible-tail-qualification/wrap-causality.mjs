// Verify archived data and summarize the native held-action forks.
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import fs from 'node:fs';
const base='assets/research-evidence/pond-flexible-tail-wrap-causality-v1';
const folder=base+'/replay';
function csv(file) {
  const [head,...rows]=fs.readFileSync(file,'utf8').trim().split(/\r?\n/), keys=head.split(',');
  return rows.map(line=>Object.fromEntries(line.split(',').map((v,i)=>[keys[i],Number.isFinite(+v)?+v:v])));
}
const trials=new Map();
for(const name of fs.readdirSync(folder).filter(s=>s.endsWith('.csv')).sort()){
  for(const r of csv(folder+'/'+name)){
    const key=[r.source,r.bin,r.dir,r.angle,r.arm].join('/');
    if(!trials.has(key))trials.set(key,[]);
    trials.get(key).push(r);
  }
}
const sum=a=>a.reduce((u,v)=>u+v,0),avg=a=>sum(a)/a.length;
const num=x=>Math.round(x*1000)/1000;

const highest=(rows,key)=>Math.max(...rows.map(r=>r[key]));
const incident=trials.get('recorded/-1/-1/0/native');
const old='assets/research-evidence/pond-flexible-tail-speed-surge-v1/readout/';
const archived=csv(old+'actual.csv').filter(r=>r.control>=75080);
for(const [i,r] of incident.entries()){
  const o=archived[i];
  assert.equal(r.control+4*i,o.control);
  for(const [a,b] of [['before','inst_speed'],['after','next_speed'],['target','target'],['work_nJ','work_nJ']])assert.equal(r[a],o[b]);
}
const timings=[];
for(const [sub,name] of [['replay','wrap-causality'],['controls','wrap-controls']]){
  const receipt=JSON.parse(fs.readFileSync(base+'/'+sub+'/receipt.json','utf8').replace(/^\uFEFF/,''));
  const hash=file=>createHash('sha256').update(fs.readFileSync(file)).digest('hex').toUpperCase();
  assert.equal(receipt.source,hash('tools/pond-flexible-tail-chooser/'+name+'.cpp'));
  assert.equal(receipt.optimizer_steps,0);
  for(const pin of receipt.inputs)assert.equal(hash(pin.file),pin.sha256);
  timings.push(receipt.wall_s);
}
assert.equal(trials.size,232);
const rows=Array.from(trials.values());
for(const a of rows){
  assert.equal(a.length,80);
  a.forEach((r,i)=>assert(r.k===i&&r.substeps===64&&!r.fault));
}
function metrics(a){
  const high=a.slice(6).filter(r=>r.half_s_mm_s>=20);
  let run=0,maxrun=0;
  for(const r of a.slice(6)){run=r.half_s_mm_s>=20?run+1:0;maxrun=Math.max(run,maxrun)}
  return {arm:a[0].arm,peak:num(highest(a,'after')),peakHalf:num(highest(a.slice(6),'half_s_mm_s')),
    first20:high.length?num((high[0].k+1)*.08):null,longestSamples:maxrun,powerFirst2p4:num(sum(a.slice(0,30).map(r=>r.work_nJ))/2400)};
}
const recorded=rows.filter(a=>a[0].source==='recorded').map(metrics);
const response=[],eps=[],phases=[];
for(const dir of [-1,1]){
  const side=rows.filter(a=>a[0].dir===dir&&a[0].angle===172);
  for(const arm of ['native','one','sign','continuous']){
    const group=side.filter(a=>a[0].arm===arm);
    assert.equal(group.length,16);
    const power=[];
    for(const a of group){
      const w=a.at(-1).first_wrap;
      assert(w>0&&w+25<=80);
      const ident=[a[0].source,a[0].bin,dir,172,'native'].join('/');
      const control=trials.get(ident);
      assert.equal(w,control.at(-1).first_wrap);
      for(let i=0;i<w;i++)assert.equal(a[i].after,control[i].after);
      const p=sum(a.slice(w,w+25).map(r=>r.work_nJ))/2000;
      power.push(p);
      const v=metrics(a);
      phases.push({source:a[0].source,bin:a[0].bin,phase:num(a[0].phase_deg),dir,wrap_s:num(w*.08),power2s:num(p),...v});
    }
    const mm=group.map(metrics);
    response.push({dir,arm,n:group.length,meanPower2s:num(avg(power)),above20:mm.filter(v=>v.first20!==null).length,
      above20ForOneSecond:mm.filter(v=>v.longestSamples>=14).length,meanPeakHalf:num(avg(mm.map(m=>m.peakHalf)))});
  }
  for(const a of rows.filter(a=>a[0].dir===dir&&a[0].arm==='before')){
    const id=[a[0].source,a[0].bin,dir,180].join('/');
    const [within,across]=['same','across'].map(arm=>trials.get(id+'/'+arm));
    for(const b of [within,across]){
      assert.equal(a[0].before,b[0].before);
      assert.equal(a[0].x1,b[0].x1);
      assert(Math.abs(Math.abs(a[0].facing-b[0].facing)-.02)<.001);
    }
    assert(a[0].x4*across[0].x4<0&&a[0].x4*within[0].x4>0);
    eps.push({dir,across:Math.abs(a[0].target-across[0].target),within:Math.abs(a[0].target-within[0].target),
              highBefore:metrics(a).first20!==null,highAcross:metrics(across).first20!==null});
  }
}
assert.equal(eps.length,32);
const seam={n:eps.length,meanAbsTargetAcross:avg(eps.map(e=>e.across)),meanAbsTargetWithin:avg(eps.map(e=>e.within)),
  changedThreshold:eps.filter(e=>e.highBefore!==e.highAcross).length};

const sw=csv(base+'/controls/southwest.csv'),natural=sw.filter(r=>r.bin<0);
const swtable=[];
for(const angle of [-150,-120,120,150])for(const dir of [-1,1]){
  const arcs=Array.from({length:8},(_,i)=>sw.filter(r=>r.bin===i&&r.angle===angle&&r.dir===dir));
  const peaks=arcs.map(a=>Math.max(...a.slice(7).map(r=>r.half)));
  const first=arcs.map(a=>a.findIndex((r,i)=>i>0&&Math.abs(r.error-a[i-1].error)>300));
  const before=arcs.map((a,i)=>a.slice(7,first[i]<0?a.length:first[i]+1).some(r=>r.half>=20));
  swtable.push({angle,dir,wrap:first.filter(t=>t>=0).length,pre:before.filter(Boolean).length,high:peaks.filter(p=>p>=20).length,noWrapHigh:peaks.filter((p,i)=>p>=20&&first[i]<0).length,mean:num(avg(peaks)),min:num(Math.min(...peaks)),max:num(Math.max(...peaks))});
}

assert.equal(natural.length,1701);
assert.equal(sw.length,1701+64*81);
assert(sw.every(r=>!r.fault));
const swarchive=csv(old+'endurance_southwest.csv').filter(r=>r.control<=6800);
for(const r of swarchive){
  const v=natural[r.control/4];
  assert(v.action===r.action&&Math.abs(v.speed-r.inst)<1e-6&&Math.abs(v.beat-r.beat)<1e-6);
}
const swPeak=natural.filter(r=>r.control>=5000&&r.control<=6600);
assert(swPeak.every(r=>r.reliable));
const southwest={archivedChecks:swarchive.length,maxAbsError:num(Math.max(...natural.filter(r=>r.reliable).map(r=>Math.abs(r.error)))),
 peak:swPeak.reduce((a,b)=>a.half>b.half?a:b)};
const report={timings,recorded,response,seam,swtable,southwest};
for(const [file,data] of [['results.json',JSON.stringify(report,null,2)],['phases.csv',[Object.keys(phases[0]),...phases.map(r=>Object.values(r))].map(r=>r.join(',')).join('\n')]]){
  const path=base+'/'+file;
  if(fs.existsSync(path))assert.equal(fs.readFileSync(path,'utf8').replaceAll('\r',''),data+'\n');
  else fs.writeFileSync(path,data+'\n',{flag:'wx'});
}
console.table(response);
console.log(seam);
console.table(recorded);

// Draw plotted endpoints directly from the replay. The x values are window ends.
const X=t=>(82+t*127.5).toFixed(2),Y=v=>(386-v*11).toFixed(2);
const chart=[
  '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 565" width="960" height="565" role="img" aria-labelledby="title desc">',
  '<title id="title">Which part of the turn caused the speed surge?</title>',
  '<desc id="desc">The original and delayed sign changes both reach 23 mm/s. Keeping the old sign in an offline test limits the peak to 9.53 mm/s.</desc>',
  '<rect width="960" height="565" fill="#fcfbf6"/>',
  '<g font-family="Segoe UI, Arial, sans-serif" fill="#183531" font-size="15">',
  '<text x="43" y="40" font-size="25" font-weight="650">Delaying the sign change delayed the surge</text>',
  '<text x="44" y="69" font-size="16">Half-second travel speed in mm/s  ·  Same 12 mm/s request and right turn throughout</text>'
];
for(const v of [0,5,10,15,20,25]){
  chart.push('<path d="M82 '+Y(v)+' H898" stroke="#d4ded9"/><text x="67" y="'+Y(v-.45)+'" text-anchor="end">'+v+'</text>');
}
for(const t of [0,.8,1.6,2.4,3.2,4,4.8,5.6,6.4]){
  chart.push('<text text-anchor="middle" x="'+X(t)+'" y="411">'+t.toFixed(1)+'</text>');
}
chart.push('<text x="490" text-anchor="middle" y="439">Seconds since the fork at 1,501.60 s</text>');
chart.push('<path d="M82 254 H898" stroke="#88908b" stroke-dasharray="4 4"/><text x="898" text-anchor="end" y="247">Requested 12</text>');
for(const [t,label] of [[.32,'Sign changed'],[1.12,'Delayed']]){
  chart.push('<path d="M'+X(t)+' 129 V386" stroke="#687e80" stroke-dasharray="3 5"/><text font-size="13" text-anchor="middle" x="'+X(t)+'" y="121">'+label+'</text>');
}
for(const [idx,[arm,color,dash,label]] of [
  ['native','#006d66','','Original feedback'],
  ['delay','#aa4f15','9 5','Sign delayed 0.8 s'],
  ['sign','#594596','3 5','Previous sign retained']
].entries()){
  const a=trials.get('recorded/-1/-1/0/'+arm);
  const path=a.map(r=>X(.08*(r.k+1))+','+Y(r.half_s_mm_s)).join(' ');
  const x=73+idx*273;
  chart.push('<polyline fill="none" stroke="'+color+'" stroke-width="3.5" stroke-linejoin="round" stroke-dasharray="'+dash+'" points="'+path+'"/>',
    '<path d="M'+x+' 478 h39" stroke="'+color+'" stroke-width="4" stroke-dasharray="'+dash+'"/><text x="'+(x+51)+'" y="483">'+label+'</text>');
}
chart.push('<text x="46" y="532" fill="#475c59">Only the course-error inputs differed. The two altered readings were offline experiments. Motor 88 stayed frozen.</text></g></svg>');
const figure=base+'/speed.svg';
const svg=chart.join('\n')+'\n';
if(fs.existsSync(figure))assert.equal(fs.readFileSync(figure,'utf8').replaceAll('\r',''),svg);
else fs.writeFileSync(figure,svg,{flag:'wx'});

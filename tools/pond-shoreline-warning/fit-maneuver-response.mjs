// Rebuild the 15 response coefficients from the declared fit split only.
// node fit-maneuver-response.mjs <warning data/data/traces>
import fs from 'node:fs';
import path from 'node:path';
const root=process.argv[2];
for(let speed=0;speed<3;speed++) for(const rate of [-8,-4,0,4,8]) {
  const file=path.join(root,`start8-speed${speed}-heading0-h24-rate${rate}.csv`);
  const rows=fs.readFileSync(file,'utf8').trim().split(/\r?\n/).slice(1).map(r=>r.split(',').map(Number));
  const cue=rows[0], vx=cue[6], vz=cue[7], v0=Math.hypot(vx,vz);
  const samples=rows.filter((r,i)=>i>0 && i%5===0 && r[1]<=24.001 && !r[15]);
  function score([omega,tau,vEnd,vtau]) {
    let x=0,z=0,t=0,total=0;
    for(const r of samples) {
      const mid=(r[1]+t)/2,dt=r[1]-t;
      const a=omega*Math.PI/180*(mid-tau*(1-Math.exp(-mid/tau)));
      const v=(vEnd+(v0*1000-vEnd)*Math.exp(-mid/vtau))*.001;
      x+=v*(vx*Math.cos(a)+vz*Math.sin(a))/v0*dt;
      z+=v*(vz*Math.cos(a)-vx*Math.sin(a))/v0*dt;
      total+=(x-r[3]+cue[3])**2+(z-r[5]+cue[5])**2;t=r[1];
    }
    return total/samples.length;
  }
  const min=[-14,.3,4,.4],max=[14,14,26,20];
  let best=[rate,2,v0*1000,3],cost=score(best);
  for(const scale of [1,.5,.2,.08,.025,.008]) {
    const steps=[1,.8,1,.8].map(s=>s*scale);
    for(let iter=0;iter<500;iter++) {
      let next=best,loss=cost;
      for(let j=0;j<4;j++) for(const d of [-1,1]) {
        const p=[...best];p[j]+=d*steps[j];
        if(p[j]<min[j]||p[j]>max[j])continue;
        const e=score(p);if(e<loss){loss=e;next=p;}
      }
      if(next===best)break;best=next;cost=loss;
    }
  }
  console.log(`${speed},${rate},${best.map(v=>v.toFixed(4)).join(',')},${(1000*Math.sqrt(cost)).toFixed(3)}`);
}


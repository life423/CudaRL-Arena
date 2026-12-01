// Estimate response to a held heading from independent open-water releases.
// Usage: node fit-release.mjs <release-fit directory>
import fs from 'node:fs';
import path from 'node:path';
const dir=process.argv[2];
for(let speed=0;speed<3;speed++){
  const full=fs.readdirSync(dir).filter(n=>n.startsWith('speed'+speed+'-')&&n.endsWith('.csv')).map(n=>fs.readFileSync(path.join(dir,n),'utf8').trim().split(/\r?\n/).slice(1).map(line=>line.split(',').map(Number)));
  const traces=full.filter(rows=>rows.at(-1)?.[0]>=23.999);
  function score([gain,tau,tv,vEnd]){
    let loss=0,samples=0;
    for(const rows of traces){
      const [, , , v0, rate, held]=rows[0];let x=0,z=0,t=0;
      for(const r of rows.slice(1)){
        const mid=(r[0]+t)*.5,dt=r[0]-t;
        const decay=Math.exp(-mid/tau);
        const angle=gain*held*(1-decay)+(rate-gain*held/tau)*mid*decay;
        const v=(vEnd*.001)+(v0-vEnd*.001)*Math.exp(-mid/tv);
        x+=v*Math.cos(angle)*dt;z+=v*Math.sin(angle)*dt;
        loss+=(x-r[1])**2+(z-r[2])**2;t=r[0];++samples;
      }
    }
    return loss/samples;
  }
  let best=[1,1,2,[8.85,10.22,11.67][speed]],loss=score(best);
  for(const scale of [1,.3,.1,.03,.01]){
    const steps=[.1,.4,.7,.3].map(s=>s*scale);
    for(let it=0;it<500;++it){
      let next=best,err=loss;
      for(let j=0;j<4;++j)for(const sign of [-1,1]){
        const p=[...best];p[j]+=sign*steps[j];if(p[j]<[0,.1,.1,4][j]||p[j]>[2,12,12,22][j])continue;
        const e=score(p);if(e<err){next=p;err=e;}
      }
      if(next===best)break;best=next;loss=err;
    }
  }
  console.log([speed,traces.length,...best.map(x=>x.toFixed(4)),(1000*Math.sqrt(loss)).toFixed(3)].join(','));
}


// node tools/pond-use-figures.mjs [--write]
// Draws the figures in the "Where else it could work" part of The AI page.
// Racing and pole code left the project on October 30. Its geometry, constants and saved
// frames come from commit 63f5256c: src/envs/racing/racing.h and race.h,
// src/envs/cartpole/cartpole.h, docs/images/racing-traffic.png and cartpole-solved.png.
import assert from 'node:assert/strict';
import {readFileSync,writeFileSync} from 'node:fs';
const site='website/dist/assets/';
const n1=v=>Math.round(v*10)/10, xy=([x,y])=>n1(x)+','+n1(y);
const pts=a=>a.map(xy).join(' ');
function save(name,w,h,title,art) {
  const svg=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 '+w+' '+h+'" fill="none" stroke-linejoin="round" stroke-linecap="round">',
    '<title>'+title+'</title>',...art,'</svg>',''].join('\n');
  if(process.argv.includes('--write')) writeFileSync(site+name,svg);
  else assert.equal(readFileSync(site+name,'utf8').replaceAll('\r\n','\n'),svg,name);
  console.log(name,svg.length);
}

// ---- Racing: the real circuit, eight cars from a saved frame, and one car's nine sensors.
const anchors=[[42,-24],[42,0],[42,24],[36,32],[24,32],[18,26],[18,18],[15.657,12.343],[10,10],[4.343,12.343],[2,18],[2,26],
  [-5,32],[-28,32],[-40,24],[-40,12],[-36,2],[-40,-10],[-40,-24],[-30,-32],[0,-32],[32,-32]];
const N=64, C=anchors.length;
const centre=Array.from({length:N},(_,k)=>{
  const u=k*C/N,i=Math.floor(u),a=u-i,b=a*a,c=b*a,[p,q,r,s]=[i+C-1,i,i+1,i+2].map(j=>anchors[j%C]);
  return [0,1].map(d=>.5*(2*q[d]+(-p[d]+r[d])*a+(2*p[d]-5*q[d]+4*r[d]-s[d])*b+(-p[d]+3*q[d]-3*r[d]+s[d])*c));
});
const wall=side=>centre.map((c,k)=>{
  const p=centre[(k+N-1)%N],q=centre[(k+1)%N],dx=q[0]-p[0],dy=q[1]-p[1],l=Math.hypot(dx,dy);
  const half=(k>=14&&k<=31)||(k>=42&&k<=50)?3.2:4;
  return [c[0]+side*half*dy/l,c[1]-side*half*dx/l];
});
const outer=wall(1),inner=wall(-1);
// The frame's white wall lines span these pixels. They fix its scale.
const frame={left:497.5,right:1110.5,top:70.5,bottom:562.5};
const ox=outer.map(p=>p[0]),oy=outer.map(p=>p[1]);
const ppm=(frame.right-frame.left)/(Math.max(...ox)-Math.min(...ox));
assert(Math.abs(ppm-(frame.bottom-frame.top)/(Math.max(...oy)-Math.min(...oy)))<.05);
const world=([x,y])=>[Math.min(...ox)+(x-frame.left)/ppm,Math.max(...oy)-(y-frame.top)/ppm];
// Body centre and white nose dot of each car, in pixels.
const cars=[[1096.1,382.6,1096,369],[1053.8,126.6,1045,115],[908.3,214.5,905,228],[793.7,142.7,786,131],
  [535.1,170.6,528,182],[531.2,418.7,531,432],[739,548.8,753,549],[945.8,544.4,960,543]].map(([x,y,nx,ny])=>{
  const p=world([x,y]),q=world([nx,ny]); return {p,heading:Math.atan2(q[1]-p[1],q[0]-p[0])};
});
function ray(p,d) {
  let best=40;
  for(const w of [outer,inner]) for(let k=0;k<N;k++) {
    const a=w[k],b=w[(k+1)%N],ex=b[0]-a[0],ey=b[1]-a[1],den=d[0]*ey-d[1]*ex;
    if(Math.abs(den)<1e-9) continue;
    const wx=a[0]-p[0],wy=a[1]-p[1],t=(wx*ey-wy*ex)/den,s=(wx*d[1]-wy*d[0])/den;
    if(t>=0&&s>=0&&s<=1) best=Math.min(best,t);
  }
  for(const o of cars) {
    const x=o.p[0]-p[0],y=o.p[1]-p[1],along=x*d[0]+y*d[1],disc=2.25**2-(x*x+y*y-along*along);
    if(o.p!==p&&disc>=0&&along>=0) best=Math.min(best,Math.max(0,along-Math.sqrt(disc)));
  }
  return best;
}
const S=10,view=([x,y])=>[(x+46.5)*S,(37-y)*S];
const seer=cars[2];
const rays=Array.from({length:9},(_,r)=>{
  const a=seer.heading+(r-4)*Math.PI/8,d=[Math.cos(a),Math.sin(a)],l=ray(seer.p,d);
  return [seer.p,[seer.p[0]+l*d[0],seer.p[1]+l*d[1]]].map(view);
});
const paint=['#e8a265','#c1dfcb','#f3cd9c','#9bc5af','#fff8e8','#d98a45','#fff8e8','#7fc4ae'];
const carArt=(c,i)=>{
  const [x,y]=view(c.p);
  return '<g transform="translate('+n1(x)+' '+n1(y)+') rotate('+n1(-c.heading*180/Math.PI)+')"><rect x="-20" y="-10" width="40" height="20" rx="6" fill="'+paint[i]+'"/><path d="M4-7h5q3 7 0 14H4z" fill="#102f2a"/></g>';
};
save('track.svg',930,740,'Eight cars on the racing circuit, with the nine sensor lines of one car',[
  '<path fill-rule="evenodd" d="M'+pts(outer.map(view))+'z M'+pts(inner.map(view))+'z" fill="#183c35"/>',
  '<polygon points="'+pts(centre.map(view))+'" stroke="#6f9181" stroke-width="2" stroke-dasharray="16 20"/>',
  ...rays.map(r=>'<polyline points="'+pts(r)+'" stroke="#f3cd9c" stroke-width="2.5"/><circle cx="'+n1(r[1][0])+'" cy="'+n1(r[1][1])+'" r="5" fill="#d98a45"/>'),
  ...cars.map(carArt)]);

// ---- Pole: the same equations with no push, beside twelve trained poles from a saved frame.
const state={x:0,v:0,a:.02,w:0},fall=[];
for(let i=0;i<=110&&Math.abs(state.a)<1.35;i++) {
  if(i%4===0) fall.push(state.a);
  const s=Math.sin(state.a),c=Math.cos(state.a),t=.05*state.w**2*s/1.1;
  const aa=(9.8*s-c*t)/(.5*(4/3-.1*c*c/1.1)),xa=t-.05*aa*c/1.1;
  state.x+=.02*state.v; state.v+=.02*xa; state.a+=.02*state.w; state.w+=.02*aa;
}
const trained=[.49,.49,-.49,0,.49,.49,.99,.49,.49,.49,0,.99].map(d=>d*Math.PI/180);
const pole=(cx,a,color,width,opacity)=>{
  const tip=[cx+330*Math.sin(a),400-330*Math.cos(a)];
  return '<g opacity="'+opacity+'"><polyline points="'+pts([[cx,400],tip])+'" stroke="'+color+'" stroke-width="'+width+'"/><circle cx="'+n1(tip[0])+'" cy="'+n1(tip[1])+'" r="5" fill="#d98a45"/></g>';
};
const cart=cx=>'<rect x="'+(cx-38)+'" y="400" width="76" height="34" rx="6" fill="#183c35"/><circle cx="'+cx+'" cy="400" r="7" fill="#f3cd9c"/>';
save('poles.svg',620,452,'Left: a pole nobody pushes, falling. Right: twelve trained poles lined up at the hinge, all close to upright',[
  '<path d="M20 436H600" stroke="#8ba38b" stroke-width="2"/>',
  ...fall.map((a,i)=>pole(70,a,'#2f6b5b',3,n1(.3+.7*i/(fall.length-1)))),cart(70),
  ...trained.map(a=>pole(530,a,'#2f6b5b',3,.55)),cart(530)]);

// ---- The bank: a close-up of the recorded hour already on the case study page.
const hour=readFileSync(site+'open-hour.svg','utf8');
const [shore,path]=['polygon','polyline'].map(t=>hour.match(new RegExp('<'+t+' points="([^"]+)"'))[1]);
const route=path.split(' ').map(p=>p.split(',').map(Number)), bank=shore.split(' ').map(p=>p.split(',').map(Number));
save('turn-back.svg',1000,620,'Close-up of the east bank. Gold lines from one recorded hour curve away before they reach it',[
  '<rect width="1000" height="620" fill="#c9d3b4"/>',
  '<g transform="scale(6.2) translate(-205 -80)"><polygon points="'+shore+'" fill="#173e36" stroke="#8a4e25" stroke-width="1.6"/>',
  '<polyline points="'+pts(route)+'" stroke="#f3cd9c" stroke-width=".55"/></g>']);

// ---- Practice: 256 ponds. Each swimmer sits where the recorded hour had it at one of 256 moments.
for(const [name,cols] of [['practice-wide.svg',32],['practice.svg',16]]) {
  const rows=256/cols,W=44,H=32,ring=bank.filter((_,i)=>i%6===0).map(([x,y])=>[x*.1-18,y*.1-12.6]);
  const cells=Array.from({length:256},(_,i)=>{
    const k=Math.floor(i*(route.length-2)/256),a=route[k],b=route[k+1];
    const x=W*(i%cols+.5),y=H*(Math.floor(i/cols)+.5),px=x+a[0]*.1-18,py=y+a[1]*.1-12.6;
    const l=Math.hypot(b[0]-a[0],b[1]-a[1])||1,dx=(b[0]-a[0])/l,dy=(b[1]-a[1])/l;
    return '<use href="#p" x="'+x+'" y="'+y+'"/><path d="M'+xy([px,py])+'L'+xy([px-dx*7,py-dy*7])+'"/><circle cx="'+n1(px)+'" cy="'+n1(py)+'" r="2"/>';
  });
  save(name,W*cols,H*rows,'256 small ponds, each with one swimmer',[
    '<defs><polygon id="p" points="'+pts(ring)+'" fill="#1c4a40" stroke="#6f9181" stroke-width=".8"/></defs>',
    '<g fill="#c1dfcb" stroke="#c1dfcb" stroke-width="1.2">',...cells,'</g>']);
}

// Draws the ten line sketches on the Real-world uses page: many faint tries and the one it keeps.
// They illustrate ideas and are not results. Run with --write to update them; otherwise this checks they match.
import {readFileSync,writeFileSync} from 'node:fs';
import assert from 'node:assert/strict';
const W=640,H=150,TAU=Math.PI*2;
let seed=1;
const random=()=>{seed=(seed*48271)%2147483647;return seed/2147483647};
const between=(a,b)=>a+(b-a)*random();
const times=(n,f)=>Array.from({length:n},(_,i)=>f(i));
const line=points=>'M'+points.map(p=>p.map(v=>+v.toFixed(1)).join(' ')).join('L');
const curve=(f,n=48)=>line(times(n+1,i=>[10+(W-20)*i/n,f(i/n)]));
const clamp=(v,a=6,b=H-6)=>Math.min(b,Math.max(a,v));
const smooth=t=>t*t*(3-2*t);
const mark='fill="#183c35"',rule='fill="none" stroke="#183c35" stroke-width="1.5" stroke-dasharray="5 6"';
const across=y=>`<path ${rule} d="M10 ${y}H${W-10}"/>`;

const sketches={
  // An order sold in uneven chunks, then in even ones.
  trading:()=>{
    const stairs=cuts=>{let y=14,d='M10 14';cuts.forEach(([x,drop])=>{d+=`H${x.toFixed(1)}`;y+=drop;d+=`V${y.toFixed(1)}`});return d+`H${W-10}`};
    const tries=times(16,()=>{const n=3+Math.floor(random()*6),w=times(n,()=>between(.2,1.6)),s=w.reduce((a,b)=>a+b),x=times(n,()=>between(20,W-20)).sort((a,b)=>a-b);return stairs(x.map((v,i)=>[v,122*w[i]/s]))});
    return {tries,best:stairs(times(12,i=>[34+i*52,122/12]))};
  },
  // Market outcomes fan out; the protected portfolio stays steady.
  risk:()=>({tries:times(26,()=>{let y=75,v=0;return line(times(41,i=>{if(i){v=.72*v+between(-5,5);y=clamp(y+v)}return [10+i*15.5,y]}))}),
    best:curve(t=>75-14*t+2.5*Math.sin(t*9))}),
  // Approaches to one landing pad.
  aerospace:()=>{
    const path=(end,top)=>curve(t=>H-14-(4*top*t*(1-t)),40).replace(/[\d.]+ /g,m=>(10+(parseFloat(m)-10)*(end-10)/(W-20)).toFixed(1)+' ');
    return {tries:times(20,()=>path(between(400,632),between(50,126))),best:path(560,112),extra:`<path ${mark} d="M524 137h72v5h-72z"/>`};
  },
  // Ways around something in the road.
  vehicles:()=>{
    const pass=(side,amount,at,wide)=>curve(t=>75+side*amount*Math.exp(-(((t-at)/wide)**2)));
    return {tries:times(20,()=>pass(random()<.5?-1:1,between(14,64),between(.4,.6),between(.08,.2))),best:pass(-1,50,.5,.17),
      extra:`${across(5)}${across(H-5)}<rect ${mark} x="284" y="58" width="72" height="34" rx="7"/>`};
  },
  // A battery's charge between empty and full.
  energy:()=>({tries:times(16,()=>{const a=between(14,52),b=between(4,18),p=between(0,TAU),q=between(0,TAU),k=between(1,3);return curve(t=>clamp(75+a*Math.sin(TAU*k*t+p)+b*Math.sin(TAU*5*t+q),14,136))}),
    best:curve(t=>75+58*Math.cos(TAU*2*t)),extra:across(10)+across(140)}),
  // Temperature kept just under a limit.
  datacenters:()=>({tries:times(16,()=>{const a=between(12,40),k=between(2,6),p=between(0,TAU),m=between(50,96);return curve(t=>clamp(m+a*Math.sin(TAU*k*t+p)))}),
    best:curve(t=>58+3*Math.sin(TAU*3*t)),extra:across(42)}),
  // Settling on a set point.
  factories:()=>({tries:times(16,()=>{const k=between(2,6),d=between(1,3.6),s=between(-16,16);return curve(t=>clamp(56+s*t+78*Math.exp(-d*t)*Math.cos(TAU*k*t)),96)}),
    best:curve(t=>56+78*Math.exp(-9*t)*(1+9*t)),extra:across(56)}),
  // Routes between the same stops.
  logistics:()=>{
    const stops=[[24,96],[92,34],[168,112],[236,52],[318,118],[372,26],[452,84],[520,30],[566,122],[616,62]];
    const mixed=()=>{const a=[...stops];for(let i=a.length-1;i>0;i--){const j=Math.floor(random()*(i+1));[a[i],a[j]]=[a[j],a[i]]}return a};
    return {tries:times(5,()=>line(mixed())),best:line(stops),extra:stops.map(([x,y])=>`<circle ${mark} cx="${x}" cy="${y}" r="6"/>`).join('')};
  },
  // Every way in meets the same defence.
  security:()=>({tries:times(24,()=>{const a=between(8,142),b=between(8,142),c=between(20,130);return line([[10,a],[130,b],[270,c],[400,c+(75-c)*.3]])}),
    best:'M400 8C436 48 436 102 400 142',extra:`<circle ${mark} cx="560" cy="75" r="13"/><circle fill="none" stroke="#183c35" stroke-width="1.5" cx="560" cy="75" r="26"/>`}),
  // A dose level kept inside a band.
  medical:()=>{
    const doses=(n,jump,decay,start)=>{let y=start;const p=[];times(n*8,i=>{if(i%8===0&&i)y+=jump();else y*=decay;p.push([10+(W-20)*i/(n*8-1),clamp(140-y)])});return line(p)};
    return {tries:times(12,()=>{const j=between(14,64);return doses(4+Math.floor(random()*7),()=>j*between(.6,1.4),between(.9,.97),between(10,80))}),best:doses(8,()=>30.5,.9425,83),extra:across(48)+across(96)};
  }
};
const write=process.argv.includes('--write');
for(const [i,[name,draw]] of Object.entries(sketches).entries()) {
  seed=1009+i*7919;
  const {tries,best,extra=''}=draw();
  const svg=`<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${W} ${H}" width="${W}" height="${H}">
<path fill="none" stroke="#7f9b88" stroke-opacity=".62" stroke-width="1.1" stroke-linejoin="round" d="${tries.join('')}"/>
${extra}
<path fill="none" stroke="#9a4f1c" stroke-width="4" stroke-linejoin="round" stroke-linecap="round" d="${best}"/>
</svg>
`;
  assert(!/NaN|undefined/.test(svg),name);
  const file=`website/dist/assets/idea-${name}.svg`;
  if(write)writeFileSync(file,svg);
  else assert.equal(readFileSync(file,'utf8').replaceAll('\r\n','\n'),svg,file+' does not match this script');
  console.log(`idea-${name}.svg`,svg.length);
}

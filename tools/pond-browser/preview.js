const mat=document.querySelector('.image-mat');
const caption=document.querySelector('.hero-figure figcaption');
const photo=mat.querySelector('img');
const note=caption.lastElementChild;
const original=note.textContent;
const reduced=matchMedia('(prefers-reduced-motion: reduce)');
const mode=location.hostname==='127.0.0.1' && location.port==='43762' && new URLSearchParams(location.search).get('test');
const button=document.createElement('button');
button.type='button';
button.className='swim-toggle';
const canvas=document.createElement('canvas');
canvas.setAttribute('role','img');
canvas.setAttribute('aria-label','Overhead view of a tadpole swimming under neural control');
const stats={state:'photo',ticks:0,frames:0,substeps:0};
if(mode) {
  window.swimStats=stats;
  stats.cost=[]; stats.paint=[]; stats.intervals=[]; stats.roundTrip=[];
}
let visible=false, paused=false, worker, draw, request, timeout, idle;
let due, prev, next, received, lastFrame, lastRequest, busy, failed=false;
let rolling=0, slow=0, probe=[];
const onscreen=()=>visible && !document.hidden && !paused && !failed;
function fallback(reason) {
  failed=true;
  stats.reason=reason; stats.state='photo';
  clearTimeout(timeout); clearTimeout(idle); cancelAnimationFrame(request);
  worker?.terminate(); worker=null;
  mat.querySelector('.swimmer')?.remove(); canvas.remove(); button.remove(); draw=null;
  canvas.width=canvas.height=0;
  note.textContent=original;
  photo.removeAttribute('aria-hidden');
}
function step() {
  busy=true;
  lastRequest=performance.now();
  due=due && lastRequest-due<35 ? due+80 : lastRequest+80;
  timeout=setTimeout(()=>fallback('worker timeout'),stats.ticks?550:4000);
  worker.postMessage(1);
}
function receive({data}) {
  clearTimeout(timeout); busy=false;
  if(data.error) return fallback(data.error);
  const now=performance.now();
  const {pose,cost}=data;
  stats.ticks++;
  stats.heap=data.heap;
  stats.substeps+=pose[26];
  stats.decisions=pose[24];
  stats.first ??= [pose[0],pose[2]];
  stats.last=[pose[0],pose[2]];
  if(mode) {stats.cost.push(cost);stats.roundTrip.push(now-lastRequest);}
  prev=next || pose; next=pose; received=now;
  if(!onscreen()) return;
  // Budget 8 ms of worker compute per 80 ms of swimming, after cold start.
  if(stats.ticks>1 && probe.length<10) {
    if(cost>26) return fallback('probe budget');
    probe.push(cost);
    if(probe.length===10) {
      rolling=probe.reduce((a,b)=>a+b,0)/10;
      if(rolling>8) return fallback('probe budget');
    }
  } else if(probe.length===10) {
    rolling=.9*rolling+.1*cost;
    if(rolling>10) return fallback('sustained cost');
  }
}
function animate(now) {
  if(!onscreen())return;
  if(!busy && performance.now()>=due-1) step();
  if(probe.length===10 && (!lastFrame || now-lastFrame>=30)) {
    const begin=performance.now();
    try {
      draw(prev,next,Math.max(0,Math.min(1,(begin-received)/80)));
    } catch {return fallback('draw failed');}
    if(!canvas.isConnected) {
      mat.append(canvas);
      try { draw(prev,next,1); } catch {return fallback('draw failed');}
      photo.setAttribute('aria-hidden','true');
      note.textContent='Live on this device · CP2-3320';
      button.textContent='Pause swim';
      mat.append(button);
    }
    stats.state='live';
    stats.visibleAt ??= performance.now();
    const elapsed=performance.now()-begin;
    slow=elapsed>5 || (lastFrame && now-lastFrame>65)?slow+1:Math.max(0,slow-1);
    if(slow>=6)return fallback('frame budget');
    if(mode) {
      stats.paint.push(elapsed);
      if(lastFrame) stats.intervals.push(now-lastFrame);
    }
    lastFrame=now; stats.frames++;
  }
  request=requestAnimationFrame(animate);
}
function resize() {
  if(failed || !mat.clientWidth || !mat.clientHeight)return;
  const ratio=Math.min(1.5,720/Math.max(mat.clientWidth,mat.clientHeight));
  canvas.width=Math.round(mat.clientWidth*ratio);
  canvas.height=Math.round(mat.clientHeight*ratio);
  if(next && draw && canvas.isConnected) {
    try {draw(prev,next,1);} catch {fallback('resize failed');}
  }
}
async function start() {
  if(!onscreen() || worker)return;
  try {
    const {createScene}=await import('./scene.js');
    if(!onscreen() || worker)return;
    resize();
    draw=createScene(canvas);
    worker=new Worker(new URL('./worker.js',import.meta.url));
    worker.onerror=()=>fallback('worker failed');
    worker.onmessage=receive;
    stats.state='probe';
    step();
    request=requestAnimationFrame(animate);
  } catch(e) { fallback(String(e)); }
}
function visibility() {
  cancelAnimationFrame(request); clearTimeout(idle);
  lastFrame=0; due=0;
  if(!onscreen()) {
    if(worker)stats.state='paused';
    return;
  }
  if(worker)request=requestAnimationFrame(animate);
  else idle=setTimeout(start,350);
}
button.onclick=()=>{
  paused=!paused;
  note.textContent=paused?'Swim paused · CP2-3320':'Live on this device · CP2-3320';
  button.textContent=paused?'Resume swim':'Pause swim';
  visibility();
};
if(mode!=='still' && !reduced.matches && !navigator.connection?.saveData &&
   typeof WebAssembly==='object' && window.Worker && window.IntersectionObserver && window.ResizeObserver) {
  const ready=()=>{
    new ResizeObserver(resize).observe(mat);
    new IntersectionObserver(([entry])=>{
      visible=entry.intersectionRatio>=.2; visibility();
    },{threshold:.2}).observe(mat);
    document.addEventListener('visibilitychange',visibility);
    reduced.addEventListener('change',()=>{if(reduced.matches)fallback('reduced motion');});
  };
  if(document.readyState==='complete')ready();
  else window.addEventListener('load',ready,{once:true});
}

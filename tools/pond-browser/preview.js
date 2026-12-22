import {zoomControls} from './controls.js';

const mat=document.querySelector('.image-mat');
const caption=document.querySelector('.hero-figure figcaption');
const photo=mat.querySelector('img');
const note=caption.querySelector('.swim-status');
const guide=caption.querySelector('.watch-guide');
const stillGuide=guide.textContent;
const original=note.textContent;
const reduced=matchMedia('(prefers-reduced-motion: reduce)');
const drawer=document.querySelector('#nav-drawer');
const mode=location.hostname==='127.0.0.1' && location.port==='43762' && new URLSearchParams(location.search).get('test');
const button=document.createElement('button');
button.type='button';
button.className='swim-toggle';
const canvas=document.createElement('canvas');
canvas.setAttribute('role','img');
canvas.setAttribute('aria-label','Tadpole swimming under neural control. The gold line traces its recent path.');
const stats={state:'photo',ticks:0,frames:0,substeps:0};
if(mode) {
  window.swimStats=stats;
  stats.cost=[]; stats.paint=[]; stats.intervals=[]; stats.roundTrip=[];
}
let visible=false, paused=false, worker, draw, request, timeout, idle, removeZoom;
let lastFrame, lastRequest, busy=false, failed=false;
let rolling=0, slow=0;
const probe=[], history=[];
const stepMs=80;
let speed=8, clock=0, wall=0, shown=0, zoom=1;
// Slow devices swim at a slower pace so the simulation stays near 10% of a core.
const pace=cost=>cost>8?0:cost>4?1:cost>2?2:cost>1?4:8;
const onscreen=()=>visible && !document.hidden && !drawer?.open && !paused && !failed;
function fallback(reason) {
  failed=true;
  stats.reason=reason; stats.state='photo';
  clearTimeout(timeout); clearTimeout(idle); cancelAnimationFrame(request);
  worker?.terminate(); worker=null;
  removeZoom?.(); draw?.dispose(); canvas.remove(); button.remove(); draw=null;
  canvas.width=canvas.height=0;
  note.textContent=original;
  guide.textContent=stillGuide;
  photo.removeAttribute('aria-hidden');
}
function step(count) {
  busy=true;
  lastRequest=performance.now();
  timeout=setTimeout(()=>fallback('worker timeout'),stats.ticks?550:20000);
  worker.postMessage(count);
}
function receive({data}) {
  clearTimeout(timeout); busy=false;
  if(failed)return;
  if(data.error)return fallback(data.error);
  const {poses,heap}=data;
  const cost=data.cost/poses.length;
  for(const pose of poses) {
    stats.ticks++;
    stats.substeps+=pose[26];
    stats.decisions=pose[24];
    history.push(pose);
    if(history.length>16)history.shift();
    draw.sample(pose,stats.ticks);
    if(mode) {
      stats.first ??= [pose[0],pose[2]];
      stats.last=[pose[0],pose[2]];
    }
  }
  stats.heap=heap;
  if(mode){stats.cost.push(cost);stats.roundTrip.push(performance.now()-lastRequest);}
  // Ignore compilation, then budget ~10% of one core for the simulation.
  if(stats.ticks>1 && probe.length<10) {
    probe.push(cost);
    if(probe.length===10) {
      // The median ignores one-off hiccups while a phone warms up.
      rolling=[...probe].sort((a,b)=>a-b)[5];
      speed=pace(rolling);
      if(!speed)return fallback('probe budget');
      clock=stats.ticks;
    }
  } else if(probe.length===10) {
    rolling=.9*rolling+.1*cost;
    const next=pace(rolling/1.25);
    if(!next)return fallback('sustained cost');
    if(next<speed){
      speed=next;
      if(onscreen())draw.speed(speed);
    }
  }
}
function paint() {
  const at=Math.max(0,history.length-1-(stats.ticks-shown));
  const i=Math.floor(at);
  try {draw(history[i],history[i+1]||history[i],at-i,shown,zoom);}
  catch {fallback('draw failed');}
}
function animate(now) {
  if(!onscreen())return;
  request=requestAnimationFrame(animate);
  if(probe.length<10){
    if(!busy)step(1);
    return;
  }
  // Each tick is an unmodified 80 ms native step. Never skip decisions or
  // attempt to catch up after a hidden tab, pause or long browser stall.
  if(wall)clock+=Math.min(60,Math.max(0,now-wall))*speed/stepMs;
  wall=now;
  clock=Math.min(clock,stats.ticks+6);
  const due=Math.floor(clock)-stats.ticks;
  if(!busy && due>0)step(due);
  if(lastFrame && now-lastFrame<30)return;
  const begin=performance.now();
  // Buffer 40 ms so interpolation uses real consecutive poses.
  shown=Math.max(shown,Math.min(stats.ticks,clock-40*speed/stepMs));
  if(!canvas.isConnected) {
    mat.append(canvas);
    draw.speed(speed);
    photo.setAttribute('aria-hidden','true');
    button.textContent='Pause swim';
    mat.append(button);
    removeZoom=zoomControls(mat,value=>{zoom=value;if(draw)paint()});
  }
  paint();
  if(failed)return;
  stats.state='live';
  stats.visibleAt ??= performance.now();
  const elapsed=performance.now()-begin;
  slow=elapsed>5 || (lastFrame && now-lastFrame>65)?slow+1:Math.max(0,slow-1);
  if(slow>=6) {
    if(!draw.dropEngine())return fallback('frame budget');
    slow=0;
    paint();
    if(failed)return;
  }
  if(mode) {
    stats.paint.push(elapsed);
    if(lastFrame)stats.intervals.push(now-lastFrame);
  }
  lastFrame=now; stats.frames++;
}
function resize() {
  if(failed || !mat.clientWidth || !mat.clientHeight)return;
  const ratio=Math.min(1.75,840/Math.max(mat.clientWidth,mat.clientHeight));
  canvas.width=Math.round(mat.clientWidth*ratio);
  canvas.height=Math.round(mat.clientHeight*ratio);
  if(draw && canvas.isConnected)paint();
}
async function start() {
  if(!onscreen() || worker)return;
  try {
    const {createScene}=await import('./scene.js');
    if(!onscreen() || worker)return;
    resize();
    const scene=await createScene(canvas);
    if(!onscreen() || worker)return;
    draw=scene;
    worker=new Worker(new URL('./worker.js',import.meta.url));
    worker.onerror=()=>fallback('worker failed');
    worker.onmessage=receive;
    stats.state='probe';
    step(1);
    request=requestAnimationFrame(animate);
  } catch(e) {fallback(String(e))}
}
function visibility() {
  cancelAnimationFrame(request); clearTimeout(idle);
  lastFrame=wall=0;
  if(!onscreen()) {
    if(!visible || document.hidden)draw?.hide();
    if(paused || drawer?.open)draw?.pause();
    if(worker)stats.state='paused';
    return;
  }
  if(worker){
    if(canvas.isConnected)draw.resume();
    request=requestAnimationFrame(animate);
  } else idle=setTimeout(start,350);
}
button.onclick=()=>{
  paused=!paused;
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
    drawer?.addEventListener('toggle',visibility);
    reduced.addEventListener('change',()=>{if(reduced.matches)fallback('reduced motion');});
  };
  if(document.readyState==='complete')ready();
  else window.addEventListener('load',ready,{once:true});
}

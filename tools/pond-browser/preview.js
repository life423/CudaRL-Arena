import {zoomControls,speedControl} from './controls.js';

const mat=document.querySelector('.image-mat');
const caption=document.querySelector('.hero-figure figcaption');
const photo=mat.querySelector('img');
const note=caption.querySelector('.swim-status');
const guide=caption.querySelector('.watch-guide');
const stillGuide=guide.textContent;
const reduced=matchMedia('(prefers-reduced-motion: reduce)');
const drawer=document.querySelector('#nav-drawer');
const mode=location.hostname==='127.0.0.1' && location.port==='43762' && new URLSearchParams(location.search).get('test');
const button=document.createElement('button');
button.type='button';
button.className='swim-toggle';
note.setAttribute('role','status');
// Every still says why it is still. "Play swim" is the visitor's own choice.
const reasons={
  unsupported:'Still picture · this browser can’t run the swim',
  reduced:'Still picture · reduced motion is on',
  saver:'Still picture · data saver is on',
  slow:'Still picture · too slow on this device',
  failed:'Still picture · the swim couldn’t load',
  stopped:'Still picture · the swim stopped'
};
const canvas=document.createElement('canvas');
canvas.setAttribute('role','img');
canvas.setAttribute('aria-label','Tadpole swimming under neural control. The gold line traces its recent path.');
const stats={state:'photo',ticks:0,frames:0,substeps:0};
if(mode) {
  window.swimStats=stats;
  stats.cost=[]; stats.paint=[]; stats.intervals=[]; stats.roundTrip=[];
  stats.maxBatch=0; stats.decisionJumps=0;
}
let visible=false, paused=false, worker, draw, request, timeout, idle, removeZoom, dial;
let lastFrame, lastRequest, busy=false, failed=false;
let rolling=0, slow=0, stuck=0;
const probe=[], history=[];
const stepMs=80;
// Start close enough to see the tail bend, and closer on touch-first screens.
// Choose once so a resize never changes the visitor's camera setting.
const touch=matchMedia('(pointer: coarse) and (hover: none)').matches;
const initialZoom=touch?3:2;
// Draw sharply on big screens. Drop to the lighter size before halving the rate.
const light=840;
let sharp=touch?light:1280;
// The real tail beats about once a second. Start calm: 3× on a phone, and 2× on
// a larger screen, where the same swim covers more of it.
const calmSpeed=touch && Math.min(screen.width,screen.height)<600?3:2;
// The visitor can change this limit; a slow device may stay below it.
let limit=calmSpeed;
let speed=limit, clock=0, wall=0, shown=0, zoom=initialZoom;
let chosen=false, attempt=0, sceneURL='./scene.js', calm=0, hold=10000;
// Keep the 8 ms automatic startup gate. A 3× start at its upper edge costs
// 30% of one core in the worker. At 12×, 0.6 ms per step costs 9%.
// Keep the 1× floor and the separate 20/25 ms limits for explicit Play.
const automaticFloorMs=15;
// One slow moment is not a slow device. Late frames must add up to three
// seconds. That takes about three seconds only when nearly every frame is late,
// because good time counts double. Steps must stay over budget for five seconds.
// Severe stalls (the stuck count and the worker timeout) still stop it sooner.
const slowFrameMs=3000, slowStepMs=5000;
// Measure the start for at most three seconds, and again only near the limit.
const measureMs=3000, nearLimitMs=40;
// One very slow step in ten seconds is ignored. Others count as 150 ms at most.
const spikeMs=50, spikeEvery=10000, spikeCap=150;
// At half rate, go back to full after this long with every frame good.
const fullAfterMs=20000;
let frameMs=30, over=0, probes=0, measured=false, began=0;
let spiked=-spikeEvery, smooth=0, fullAfter=fullAfterMs;
// The visitor picked this speed, so it may use up to half a core.
let picked=false, tried=0;
// A phone runs each step slowly until it has real work, so let a start or pick settle.
const settleMs=2500;
const able=cost=>cost>(chosen?20:8)?0:picked?[12,8,6,4,3,2].find(s=>s*cost<=40):cost>8?1:cost>2?3:cost>1?4:cost>.6?8:12;
const pace=cost=>Math.min(able(cost),limit);
const onscreen=()=>visible && !document.hidden && !drawer?.open && !paused && !failed;
function say(text) {
  if(note.textContent!==text)note.textContent=text;
}
function offer(why) {
  say(reasons[why]);
  button.textContent='Play swim';
  button.removeAttribute('aria-disabled');
  if(!button.isConnected)mat.append(button);
}
function fallback(why,reason=why) {
  const focused=document.activeElement!==button && (mat.contains(document.activeElement) || caption.contains(document.activeElement));
  if(why==='failed' && canvas.isConnected)why='stopped';
  failed=true; attempt++;
  stats.reason=reason; stats.state='photo';
  clearTimeout(timeout); clearTimeout(idle); cancelAnimationFrame(request);
  worker?.terminate(); worker=null;
  removeZoom?.(); dial?.remove(); draw?.dispose(); canvas.remove(); draw=null;
  canvas.width=canvas.height=0;
  guide.textContent=stillGuide;
  photo.removeAttribute('aria-hidden');
  offer(why);
  if(focused)button.focus({preventScroll:true});
}
// Begin again from the first pose, with nothing left over from the last try.
function play() {
  chosen=true; failed=paused=busy=false;
  probe.length=history.length=0;
  stats.ticks=stats.substeps=0;
  rolling=slow=stuck=clock=wall=shown=calm=over=probes=began=smooth=0; measured=false; spiked=-spikeEvery; fullAfter=fullAfterMs; frameMs=30; lastFrame=0; speed=limit; zoom=initialZoom; hold=10000;
  button.textContent='Loading…';
  button.setAttribute('aria-disabled','true');
  mat.scrollIntoView({block:'nearest'});
  visibility();
}
function watch() {
  clearTimeout(timeout);
  timeout=setTimeout(()=>fallback(stats.ticks?'slow':'failed','worker timeout'),stats.ticks?2000:20000);
}
function step(count) {
  busy=true;
  lastRequest=performance.now();
  watch();
  worker.postMessage(count);
}
function receive({data}) {
  clearTimeout(timeout); busy=false;
  if(failed)return;
  if(data.error)return fallback('failed',data.error);
  const {poses,heap}=data;
  const cost=data.cost/poses.length;
  if(mode)stats.maxBatch=Math.max(stats.maxBatch,poses.length);
  for(const pose of poses) {
    if(mode && stats.ticks && (pose[24]<stats.decisions || pose[24]>stats.decisions+1))stats.decisionJumps++;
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
  // Ignore the first call, which can include compilation.
  if(stats.ticks>1 && !measured) {
    probe.push(cost);
    began||=lastRequest;
    const late=performance.now()-began>=measureMs;
    if(probe.length===10 || late) {
      // The median ignores one-off hiccups while a phone warms up.
      rolling=[...probe].sort((a,b)=>a-b)[probe.length>>1];
      speed=pace(rolling);
      if(!speed) {
        // The page may still be loading, so measure up to three times.
        if(!late && rolling<=nearLimitMs && ++probes<3){probe.length=0;return;}
        return fallback('slow','probe budget');
      }
      measured=true;
      tried=performance.now();
      clock=stats.ticks;
    }
  } else if(measured) {
    const at=performance.now();
    if(cost>spikeMs && at-spiked>=spikeEvery)spiked=at;
    else rolling=.9*rolling+.1*Math.min(cost,spikeCap);
    // A quiet phone can run a step more slowly after startup. The measured
    // 11–12 ms steps still left room to paint and respond at normal speed.
    let next=pace(rolling/1.25) || (!chosen && rolling<=automaticFloorMs ? 1 : 0);
    if(next)over=0;
    else {
      // Ease to 1× at once, and stop only if that spell lasts.
      const now=performance.now();
      over||=now;
      if(now-over>=slowStepMs)return fallback('slow','sustained cost');
      next=1;
    }
    // Slow down at once. Speed up one level only after a long spell with room
    // to spare, and wait twice as long after every slowdown.
    if(next<speed && at-tried>=settleMs){
      hold*=2;
      setSpeed(next);
    } else if(pace(rolling*1.25)>speed){
      calm+=poses.length*stepMs/speed;
      if(calm>=hold){
        setSpeed(Math.min(speed*2,pace(rolling*1.25)));
      }
    } else calm=0;
  }
}
function setSpeed(value) {
  speed=value; calm=0;
  draw.speed(speed,picked && speed<limit?limit:0);
  dial.show(speed);
}
function paint() {
  const at=Math.max(0,history.length-1-(stats.ticks-shown));
  const i=Math.floor(at);
  try {draw(history[i],history[i+1]||history[i],at-i,shown,zoom);}
  catch {fallback('failed','draw failed');}
}
function animate(now) {
  if(!onscreen())return;
  request=requestAnimationFrame(animate);
  if(!measured){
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
  if(lastFrame && now-lastFrame<frameMs)return;
  const begin=performance.now();
  // Stay 40 ms behind so interpolation uses real consecutive poses, and at least
  // two steps, or a calm swim would hold still while it waits for the next one.
  shown=Math.max(shown,Math.min(stats.ticks,clock-Math.max(2,40*speed/stepMs)));
  if(!canvas.isConnected) {
    // Keep a pressed Play button in place so it does not lose focus.
    mat.insertBefore(canvas,button.isConnected?button:null);
    photo.setAttribute('aria-hidden','true');
    button.textContent='Pause swim';
    button.removeAttribute('aria-disabled');
    if(!button.isConnected)mat.append(button);
    dial=speedControl(mat,()=>{
      const steps=calmSpeed===2?[1,2,3,6,12]:[1,3,6,12];
      // After a speed that was too fast here, go back to the slowest.
      limit=(picked && speed<limit?0:steps.find(s=>s>(picked?limit:speed)))||1;
      picked=chosen=true; tried=performance.now();
      setSpeed(limit);
    });
    setSpeed(speed);
    removeZoom=zoomControls(mat,value=>{zoom=value;if(draw)paint()},initialZoom);
  }
  paint();
  if(failed)return;
  stats.state='live';
  stats.visibleAt ??= performance.now();
  const elapsed=performance.now()-begin;
  const gap=lastFrame?now-lastFrame:0;
  // Drawing may use a sixth of each frame. Add up late time; good time clears it twice as fast.
  slow=elapsed>frameMs/6 || gap>frameMs+35?slow+Math.min(gap,250):Math.max(0,slow-2*gap);
  // A chosen swim may look rough, but must stop before the page stops responding.
  stuck=elapsed>20 || gap>150?stuck+1:Math.max(0,stuck-1);
  if(slow>=slowFrameMs || stuck>=6) {
    const dropped=draw.dropEngine();
    // Draw the same swim half as often before giving up on it.
    const eased=!dropped && stuck<6 && (sharp>light || frameMs===30);
    if(eased && sharp>light){sharp=light;resize();}
    else if(eased)frameMs=60;
    if(!dropped && !eased && (!chosen || stuck>=6))return fallback('slow','frame budget');
    slow=smooth=0;
    if(dropped)stuck=0;
    paint();
    if(failed)return;
  } else if(frameMs===60) {
    smooth=elapsed<5 && gap<=frameMs+35?smooth+gap:0;
    // Wait twice as long after every halving, so the rate can't flicker.
    if(smooth>=fullAfter){frameMs=30; slow=smooth=0; fullAfter*=2;}
  }
  if(mode) {
    stats.frameMs=frameMs;
    stats.paint.push(elapsed);
    if(lastFrame)stats.intervals.push(now-lastFrame);
  }
  lastFrame=now; stats.frames++;
}
function resize() {
  if(failed || !mat.clientWidth || !mat.clientHeight)return;
  const ratio=Math.min(1.75,sharp/Math.max(mat.clientWidth,mat.clientHeight));
  canvas.width=Math.round(mat.clientWidth*ratio);
  canvas.height=Math.round(mat.clientHeight*ratio);
  if(draw && canvas.isConnected)paint();
}
async function start() {
  if(!onscreen() || worker)return;
  const run=attempt, stale=()=>run!==attempt || !onscreen() || worker;
  // The swimmer and the pictures load side by side.
  let current, broken=false;
  try {
    current=new Worker(new URL('./worker.js',import.meta.url));
    // Ignore anything still queued from a worker that was already replaced.
    current.onerror=()=>{broken=true;if(worker===current)fallback('failed','worker failed');};
    current.onmessage=e=>{if(worker===current)receive(e);};
    // Browsers can remember a failed module, so ask for a fresh one next time.
    const {createScene}=await import(sceneURL).catch(e=>{sceneURL='./scene.js?retry='+(attempt+1);throw e;});
    if(stale())return current.terminate();
    resize();
    const scene=await createScene(canvas);
    if(stale())return current.terminate();
    draw=scene;
    worker=current;
    if(broken)return fallback('failed','worker failed');
    stats.state='probe';
    step(1);
    request=requestAnimationFrame(animate);
  } catch(e) {
    current?.terminate();
    if(run===attempt)fallback('failed',String(e));
  }
}
function visibility() {
  cancelAnimationFrame(request); clearTimeout(idle);
  lastFrame=wall=over=began=0;
  if(!onscreen()) {
    // A sleeping tab can hold back a reply. Wait for it again on return.
    clearTimeout(timeout);
    if(!visible || document.hidden)draw?.hide();
    if(paused || drawer?.open)draw?.pause();
    if(worker)stats.state='paused';
    return;
  }
  if(worker){
    if(busy)watch();
    if(canvas.isConnected)draw.resume();
    request=requestAnimationFrame(animate);
  } else {
    say('Loading the swim…');
    idle=setTimeout(start,80);
  }
}
button.onclick=()=>{
  if(failed)return play();
  if(!canvas.isConnected)return;
  paused=!paused;
  button.textContent=paused?'Resume swim':'Pause swim';
  visibility();
};
const supported=typeof WebAssembly==='object' && window.Worker && window.IntersectionObserver && window.ResizeObserver;
if(mode!=='still' && !supported) {
  // Play could never work here, so explain the still without a dead button.
  failed=true; stats.reason='unsupported';
  say(reasons.unsupported);
} else if(mode!=='still') {
  // Nothing moves or downloads for these visitors until they press Play.
  const why=reduced.matches?'reduced':navigator.connection?.saveData?'saver':null;
  if(why) {failed=true; offer(why);}
  const ready=()=>{
    new ResizeObserver(resize).observe(mat);
    new IntersectionObserver(([entry])=>{
      visible=entry.intersectionRatio>=.2; visibility();
    },{threshold:.2}).observe(mat);
    document.addEventListener('visibilitychange',visibility);
    drawer?.addEventListener('toggle',visibility);
    reduced.addEventListener('change',()=>{if(reduced.matches)fallback('reduced','reduced motion');});
  };
  // The still picture comes first. Nothing else on the page holds up the swim.
  if(photo.complete)ready();
  else for(const event of ['load','error'])photo.addEventListener(event,ready,{once:true});
}

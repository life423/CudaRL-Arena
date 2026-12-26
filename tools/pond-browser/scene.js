// Orthographic Full pond camera from flexible_tail_preview.gd.
const angle=Math.hypot(1.4,1);
const asset=name=>new URL(name,import.meta.url).href;
// Half the tail's drawn width at each point of its spine, in meters.
const fin=[.0012,.0019,.0025,.0025,.002,.0012,.0002];
const clamp=(value,limit)=>Math.max(-limit,Math.min(limit,value));

// Isolate WebGL input from the page. The lightweight view stays visible
// throughout cold startup, and takes over if the engine fails or is closed.
function godotView(canvas) {
  const control=document.createElement('button');
  const caption=canvas.ownerDocument.querySelector('.hero-figure figcaption');
  const note=caption.querySelector('.swim-status');
  const guide=caption.querySelector('.watch-guide');
  let frame, bridge, timer, failure=null, paused=false, speed=8, tooFast=0;
  control.type='button';
  control.className='engine';
  function update() {
    const ready=frame?.classList.contains('ready');
    const status=ready?'Godot':frame?'Loading Godot…':'Live';
    // Say why a picked speed didn't stick. The button shows the speed in use.
    const text=paused?'Swim paused':tooFast && (ready || !frame)?tooFast+'× is too fast':status+' · '+speed+'× speed';
    // A repeated caption would be announced again.
    if(note.textContent!==text)note.textContent=text;
    control.textContent=ready?'Lightweight view':frame?'Cancel loading':failure?'Retry · 44 MB':'Godot view · 44 MB';
    control.title=ready?'Return to the lightweight renderer':frame?'Cancel the Godot download':'Load the Godot renderer for this swim (up to 44 MB)';
    control.disabled=paused;
    if(failure==='slow')guide.textContent='Godot slowed the page down. The swim continues in the lightweight view, with the same gold trail.';
    else if(failure)guide.textContent='Godot couldn’t load. The swim is still running in your browser. The gold line traces the tadpole’s path.';
    else guide.textContent=ready
      ? 'Godot draws this watch-only demo in 3D. Follow the gold trail or zoom in to watch the tail bend through a turn.'
      : 'This browser demo is watch-only. The gold line traces the tadpole’s path. Godot view shows the same swim in 3D.';
  }
  function stop(reason=null) {
    clearTimeout(timer);
    frame?.remove(); frame=bridge=null;
    failure=reason;
    update();
  }
  control.onclick=()=>{
    if(frame)return stop();
    const view=document.createElement('iframe');
    failure=null;
    frame=view;
    view.tabIndex=-1;
    view.title='Full pond rendered in Godot';
    view.className='godot-view';
    view.setAttribute('aria-hidden','true');
    view.srcdoc='<!doctype html><html lang="en"><title>Godot pond</title><link rel="stylesheet" href="'+asset('preview.css')+'"><body><canvas id="canvas" width="720" height="540"></canvas><script src="'+asset('pond.js')+'"></script><script src="'+asset('engine.js')+'"></script></body></html>';
    view.onload=()=>{
      if(frame!==view)return;
      bridge=view.contentWindow?.pondBridge;
      if(!bridge || bridge.error)stop('unavailable');
    };
    canvas.after(view);
    update();
    timer=setTimeout(()=>stop('unavailable'),45000);
  };
  return {
    show(p,tick,trail,zoom) {
      if(!control.isConnected && canvas.isConnected)caption.insertBefore(control,guide);
      if(bridge?.error)stop('unavailable');
      if(!bridge?.ready)return false;
      if(!bridge.frame)bridge.trail=trail.flat();
      bridge.frame=p;
      bridge.tick=tick;
      bridge.zoom=zoom;
      bridge.active=!paused;
      if(bridge.frames<3)return false;
      if(!frame.classList.contains('ready')){
        clearTimeout(timer);
        frame.classList.add('ready');
        update();
      }
      return true;
    },
    speed(value,wanted){speed=value;tooFast=wanted;update()},
    // Keep the same worker, route and zoom if only the 3D renderer is too costly.
    dropEngine(){
      if(!frame)return false;
      stop('slow');
      return true;
    },
    dispose(){clearTimeout(timer);frame?.remove();frame=bridge=null;control.remove()},
    pause(){
      paused=true;
      if(bridge)bridge.active=false;
      if(frame && !frame.classList.contains('ready'))stop();
      else update();
    },
    resume(){paused=false;update()},
    hide(){if(frame)stop()}
  };
}

export async function createScene(canvas) {
  const photo=new Image(), heads=new Image();
  photo.src=asset('pond.webp');
  heads.src=asset('heads.webp');
  await Promise.all([photo.decode(),heads.decode()]);
  // Brighten the pond once, to match the still picture. Adding 45% of the picture to
  // itself works in every browser; Safari has no canvas filters.
  const bed=document.createElement('canvas');
  bed.width=photo.naturalWidth;bed.height=photo.naturalHeight;
  const wash=bed.getContext('2d',{alpha:false});
  wash.drawImage(photo,0,0);
  wash.globalCompositeOperation='lighter';
  wash.globalAlpha=.45;
  wash.drawImage(photo,0,0);
  const ctx=canvas.getContext('2d',{alpha:false});
  const godot=godotView(canvas);
  const trail=[], p=new Float32Array(31);
  let pending;
  // Collect positions at the locator's 400 ms cadence, independently of paint.
  function sample(pose,tick) {
    if(tick%5!==0)return;
    if(pending)trail.push(pending);
    pending=[pose[28],pose[30],tick];
    if(trail.length>300)trail.shift();
  }
  function draw(prev,next,t,tick,zoom) {
    for(let i=0;i<p.length;i++)p[i]=prev[i]+(next[i]-prev[i])*t;
    if(pending && pending[2]<=tick){
      trail.push(pending);pending=null;
      if(trail.length>300)trail.shift();
    }
    if(godot.show(p,tick,trail,zoom))return;

    const w=canvas.width,h=canvas.height,s=w*zoom/1.9712;
    // Match Godot's transition from a fixed whole-pond view to following COM.
    const span=147.84/zoom;
    const u=Math.max(0,(span-20)/(147.84-20)), overview=u*u*(3-2*u);
    // Keep the viewport inside the still image without moving any physical point.
    const cx=clamp(p[28]-clamp(p[28]*overview,(span*4/3*.46-3.5)/100),.9856*(1-1/zoom));
    const cz=clamp(p[30]-clamp(p[30]*overview,(span*.46-3.5)/100),.7392*(1-1/zoom)*angle/1.4);
    const x=v=>w/2+s*(v-cx),y=(z,d)=>h/2+s*(1.4*(z-cz)-(d-p[29]))/angle;
    ctx.drawImage(bed,x(0)-w*zoom/2,y(0,-.072)-h*zoom/2,w*zoom,h*zoom);
    ctx.lineCap='round';
    ctx.strokeStyle='#ffe197';
    ctx.lineWidth=Math.max(1.4,w/500);
    for(let i=1;i<trail.length;i++){
      ctx.globalAlpha=.85*(1-(1-i/(trail.length-1))**2);
      ctx.beginPath();ctx.moveTo(x(trail[i-1][0]),y(trail[i-1][1],p[29]));
      ctx.lineTo(x(trail[i][0]),y(trail[i][1],p[29]));ctx.stroke();
    }
    ctx.globalAlpha=1;
    // One tapered fin through the sampled spine. Godot renders the full mesh.
    const spine=[], left=[], right=[];
    for(let i=3;i<=21;i+=3)spine.push([x(p[i]),y(p[i+2],p[i+1])]);
    for(let i=0;i<fin.length;i++){
      const a=spine[Math.max(0,i-1)],b=spine[Math.min(fin.length-1,i+1)];
      const length=Math.hypot(b[0]-a[0],b[1]-a[1])||1,wide=Math.max(.4,s*fin[i])/length;
      const dx=(a[1]-b[1])*wide,dy=(b[0]-a[0])*wide;
      left.push([spine[i][0]+dx,spine[i][1]+dy]);right.unshift([spine[i][0]-dx,spine[i][1]-dy]);
    }
    ctx.fillStyle='#7cc7a2';
    ctx.beginPath();ctx.moveTo(...left[0]);
    for(const side of [left,right]){
      ctx.lineTo(...side[0]);
      for(let i=1;i<side.length-1;i++)ctx.quadraticCurveTo(...side[i],(side[i][0]+side[i+1][0])/2,(side[i][1]+side[i+1][1])/2);
      ctx.lineTo(...side.at(-1));
    }
    ctx.closePath();ctx.fill();
    const a=(64+Math.round(Math.atan2(p[2]-p[5],p[0]-p[3])*32/Math.PI))%64;
    const r=s*.015,tile=heads.naturalWidth/8;
    ctx.drawImage(heads,a%8*tile,Math.floor(a/8)*tile,tile,tile,x(p[0])-r,y(p[2],p[1])-r,2*r,2*r);
    if(span>=80){
      const radius=Math.max(10,w*13.8/720,.023*s);
      ctx.strokeStyle='#ffe197';ctx.lineWidth=Math.max(1.4,w/500);
      ctx.beginPath();ctx.ellipse(x(p[28]),y(p[30],p[29]),radius,radius*1.4/angle,0,0,2*Math.PI);ctx.stroke();
    }
  }
  return Object.assign(draw,godot,{sample});
}

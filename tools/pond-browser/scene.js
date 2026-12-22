// Top-down illustration. The only motion inputs are the native head and seven spine points.
const tau = 2 * Math.PI;
function ellipse(c,x,y,a,b,angle,color) {
  c.beginPath();
  c.ellipse(x,y,a,b,angle,0,tau);
  c.fillStyle=color;
  c.fill();
}

// Draw the stationary bed once. Dimensions are in millimetres.
function landscape() {
  const bed = document.createElement('canvas');
  bed.width=1680; bed.height=1260;
  const c=bed.getContext('2d',{alpha:false});
  c.scale(.7,.7);
  c.translate(1200,900);
  let seed=42;
  function random() {
    seed=(Math.imul(1664525,seed)+1013904223)>>>0;
    return seed/4294967296;
  }
  c.fillStyle='#748657';
  c.fillRect(-1200,-900,2400,1800);
  c.save();
  c.scale(880,600);
  const water=c.createRadialGradient(0,0,0,0,0,1);
  for (const [t,color] of [[0,'#22635f'],[.5,'#397b71'],[.78,'#69a392'],[.95,'#95b88b'],[1,'#b1bd78']])
    water.addColorStop(t,color);
  ellipse(c,0,0,1,1,0,water);
  c.restore();
  for(let i=0;i<540;i++) {
    const x=random()*2000-1000, y=random()*1500-750, r=20+random()*110;
    const light=c.createRadialGradient(x,y,0,x,y,r);
    light.addColorStop(0,i%2?'#f5ffd820':'#072e3226');
    light.addColorStop(1,i%2?'#f5ffd800':'#072e3200');
    ellipse(c,x,y,r,r,0,light);
  }
  for(let i=0;i<650;i++) {
    const angle=tau*random(), d=i<400?.98+random()*.15:Math.sqrt(random());
    const x=880*d*Math.cos(angle),y=600*d*Math.sin(angle);
    if(Math.abs(x)<65 && Math.abs(y)<38) continue;
    const r=3+random()**2*(d>.95?42:17);
    c.globalAlpha=d>.95?.93:.27;
    ellipse(c,x+r*.18,y+r*.38,r,r*.72,angle,'#082e2e88');
    const stone=c.createLinearGradient(x-r,y-r,x+r,y+r);
    stone.addColorStop(0,'#d8d9ae'); stone.addColorStop(1,'#516762');
    ellipse(c,x,y,r,r*.72,angle,stone);
  }
  c.globalAlpha=1;
  for (let i=0;i<6000;i++) {
    ellipse(c,random()*1900-950,random()*1400-700,.4+random()*1.3,.6,0,'#d4f2c95e');
  }
  // Submerged fronds, ripples of light and silt at the bottom of the pond.
  for(let i=0;i<95;i++) {
    const x=i===0?-79:i===1?90:random()*1660-830;
    const y=i===0?65:i===1?-84:random()*1060-530;
    if (Math.abs(x)<70 && Math.abs(y)<45) continue;
    for(let j=0;j<7;j++) {
      const a=-2.9+random()*2.8,r=11+random()*28;
      const dx=r*Math.cos(a), dy=r*Math.sin(a);
      c.beginPath(); c.moveTo(x,y);
      c.quadraticCurveTo(x+dx*.5-4,y+dy*.45,x+dx,y+dy);
      c.quadraticCurveTo(x+dx*.4+2,y+dy*.64,x,y);
      c.fillStyle=j%2?'#183f3b60':'#98bd734f'; c.fill();
      c.beginPath(); c.moveTo(x,y); c.lineTo(x+dx*.9,y+dy*.9);
      c.lineWidth=.6; c.strokeStyle='#cbe79830'; c.stroke();
    }
  }
  for(let i=0;i<1600;i++) {
    const x=random()*1800-900,y=random()*1200-600;
    const len=8+random()*35;
    c.beginPath(); c.moveTo(x,y);
    c.bezierCurveTo(x+len*.3,y-10,x+len*.6,y+4,x+len,y-2);
    c.strokeStyle='#d8fff120'; c.lineWidth=.5+random()*.6; c.stroke();
  }
  // Reeds and lily pads along the bank.
  for(let i=0;i<100;i++) {
    const a=tau*random(), d=.78+random()*.23, x=880*d*Math.cos(a),y=600*d*Math.sin(a);
    for(let j=0;j<6;j++) {
      const b=random()*tau,r=6+random()*20;
      ellipse(c,x+r*Math.cos(b),y+r*Math.sin(b),r,2,b,j%2?'#426a3c':'#91ac5a');
    }
    if(i%3) continue;
    const r=random()*20+12;
    ellipse(c,x+3,y+6,r,r,0,'#072e3266');
    c.beginPath(); c.moveTo(x,y); c.arc(x,y,r,a,a+tau-.34); c.closePath();
    c.fillStyle=i%2?'#b1c96b':'#84b263'; c.fill();
  }
  return bed;
}

export function createScene(canvas) {
  const water=canvas.getContext('2d',{alpha:false});
  const sprite=document.createElement('canvas');
  sprite.setAttribute('aria-hidden','true');
  sprite.className='swimmer';
  const c=sprite.getContext('2d');
  if (!c || !water) throw Error('Canvas unavailable');
  const bed=landscape();
  const p=new Float32Array(24);
  let camX, camY, originX, originY, lastSize;
  function creature(shadow) {
    c.save();
    if(shadow) { c.translate(5,8); c.globalAlpha=.26; }
    // Taper the membrane around the physical centreline.
    for(const fin of [true,false]){
      c.beginPath();
      for(const sign of [1,-1]) {
        for(let k=0;k<8;k++) {
          const i=sign>0?k:7-k, j=3*i;
          const l=Math.max(0,j-3),r=Math.min(j+3,21);
          const a=Math.atan2(p[r+2]-p[l+2],p[r]-p[l]);
          const w=sign*(fin?3.8:1.7)*(1-i/7)+sign*.22;
          c.lineTo(p[j]-w*Math.sin(a),p[j+2]+w*Math.cos(a));
        }
      }
      c.closePath();
      c.fillStyle=shadow?'#062627':fin?'#a4e9d080':'#123e40';
      c.fill();
    }
    c.translate(p[0],p[2]);
    c.rotate(Math.atan2(p[2]-p[5],p[0]-p[3]));
    const length=Math.hypot(p[0]-p[3],p[2]-p[5]);
    const skin=c.createRadialGradient(3,-3,1,0,0,length);
    skin.addColorStop(0,'#82e1c0'); skin.addColorStop(.55,'#389888'); skin.addColorStop(1,'#103d40');
    ellipse(c,0,0,length,7.5,0,shadow?'#062627':skin);
    if(!shadow) {
      for(const sign of [-1,1]){
        ellipse(c,4,sign*5.4,2.3,2,0,'#eee8c1');
        ellipse(c,4.6,sign*5.4,1.45,1.5,0,'#102d31');
        ellipse(c,5,sign*5.4-.6,.55,.55,0,'white');
      }
      for(let i=0;i<5;i++) ellipse(c,-2-i*1.5,Math.sin(i)*2,.55,.55,0,'#efedafaa');
    }
    c.restore();
  }
  return function draw(prev,next,t) {
    for(let i=0;i<24;i++) p[i]=1000*(prev[i]+(next[i]-prev[i])*t);
    const w=canvas.width,h=canvas.height, scale=Math.min(w,h)/(230*1.38);
    camX ??= p[0]; camY ??= p[2];
    camX+=.012*(p[0]-camX); camY+=.012*(p[2]-camY);
    // The bed scrolls as one cached layer. Only the swimmer is redrawn each frame.
    if(lastSize!==w+h*1000 || Math.abs(camX-originX)>30 || Math.abs(camY-originY)>30) {
      lastSize=w+h*1000; originX=camX; originY=camY;
      const zoom=scale;
      water.setTransform(zoom,0,0,zoom,w/2-zoom*originX,h/2-zoom*originY);
      water.drawImage(bed,-1200,-900,2400,1800);
      sprite.width=sprite.height=Math.ceil(scale*165);
    }
    const px=canvas.clientWidth/w*scale;
    canvas.style.transform='translate3d('+((originX-camX)*px)+'px,'+((originY-camY)*px)+'px,0)';
    if(canvas.isConnected && !sprite.isConnected)canvas.after(sprite);
    const size=165*px;
    sprite.style.width=sprite.style.height=size+'px';
    sprite.style.transform='translate3d('+((p[0]-camX)*px-size/2)+'px,'+((p[2]-camY)*px-size/2)+'px,0)';
    c.resetTransform();
    c.clearRect(0,0,sprite.width,sprite.height);
    const s=sprite.width/165;
    c.setTransform(s,0,0,s,sprite.width/2-s*p[0],sprite.height/2-s*p[2]);
    creature(true); creature(false);
  };
}

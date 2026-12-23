// node tools/pond-learning-figures.mjs <whole-pond-runs> [--write]
// Draws the figures on the How it learns page. The three minutes and the 256 ponds are recorded
// test swims of the released swimmer. The loop, choice and timeline drawings are illustrations.
import {readFileSync,writeFileSync,readdirSync} from 'node:fs';
import {join} from 'node:path';
import assert from 'node:assert/strict';

const [swim,mode]=process.argv.slice(2);
const n1=v=>Math.round(v*10)/10;
const source=file=>readFileSync(file,'utf8');
const mint='#bce6c8', gold='#ffd18d';

// Every number drawn below comes from the released source.
assert.match(source('tools/pond-food/live_train.cu'),/constexpr int worlds = 256, decisions = 16/);
assert.match(source('tools/pond-food/live_train.cu'),/int episode_decisions = 225; \/\/ 3 minutes/);
assert.match(source('tools/pond-food/live_train.cu'),/PpoCoefficients coefficients\{\.20f/);
assert.match(source('tools/pond-whole-pond/train.cu'),/PpoCoefficients coefficients\{\.20f/);
assert.match(source('tools/pond-food/food.h'),/eat_radius_m = \.015f/);
assert.match(source('tools/pond-food/food.h'),/pellet_radius_m = \.002f/);
assert.match(source('tools/pond-food/food.h'),/shallowest_rest_m = -\.015f/);
assert.match(source('tools/pond-whole-pond/whole_pond.h'),/offsets\[commit_offsets\]\{-90\.f, -45\.f, -20\.f, 0\.f, 20\.f, 45\.f, 90\.f\}/);
assert.equal(JSON.parse(source('flexible-tail-preview/habitat.json')).floor_y_m,-.18);

const load=file=>{
  const [head,...rows]=source(file).trim().split(/\r?\n/);
  assert.equal(head,'time_s,x,y,z,action,gap_mm,cells,course_error_deg,speed_mm_s');
  return rows.map(r=>r.split(',').map(Number));
};
const shore=(px,cx,cy)=>Array.from({length:120},(_,i)=>{ // pond_landscape.gd, as in pond-story-figures.mjs
  const a=2*Math.PI*i/120, e=1+.022*Math.sin(a*3+.8)+.014*Math.cos(a*5-.4)+.009*Math.sin(a*7);
  return n1(cx+.88*e*Math.cos(a)*px)+','+n1(cy+.60*e*Math.sin(a)*px);
}).join(' ');
function save(name,svg) {
  const file='website/dist/assets/'+name+'.svg';
  assert(!/NaN|undefined/.test(svg),name);
  if(mode==='--write') writeFileSync(file,svg);
  else assert.equal(source(file).replaceAll('\r\n','\n'),svg,file);
  console.log(name,svg.length);
}

// 225 choices in a row, seen from above. Gold marks the ones that changed the heading.
{
  const rows=load(join(swim,'day-cp2-3320-s8/traces/endurance_southwest.csv'));
  const span=225, turns=i=>rows.slice(i,i+span).filter(r=>r[4]%7!==3).length;
  const at=28425, part=rows.slice(at,at+span+1);
  // The shore isn't symmetric, so the frame is fitted to it with one margin all round.
  const px=392,margin=26, pts=shore(px,0,0).split(' ').map(s=>s.split(',').map(Number));
  const low=k=>Math.min(...pts.map(q=>q[k])), high=k=>Math.max(...pts.map(q=>q[k]));
  const W=Math.round(high(0)-low(0)+2*margin), H=Math.round(high(1)-low(1)+2*margin);
  const ox=n1(margin-low(0)), oy=n1(margin-low(1));
  const p=part.map(r=>[ox+px*r[1],oy+px*r[3]]);
  const changed=part.slice(0,span).map((r,i)=>[i,r[4]%7]).filter(([,o])=>o!==3);
  assert.equal(changed.length,turns(at));
  console.log('Three minutes from choice',at,'heading changed',changed.length,'of',span);
  const [ax,ay]=p.at(-3),[bx,by]=p.at(-1), face=n1(Math.atan2(by-ay,bx-ax)*180/Math.PI);
  save('learn-swim',['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 '+W+' '+H+'" fill="none" stroke-linejoin="round" stroke-linecap="round">',
    '<title>Three recorded minutes of swimming, with a dot for each choice</title>',
    '<defs><radialGradient id="skin" cx="65%" cy="32%" r="78%"><stop stop-color="#d9f4cd"/><stop offset="1" stop-color="#5caa93"/></radialGradient></defs>',
    '<rect width="'+W+'" height="'+H+'" fill="#24483b"/>',
    '<polygon points="'+shore(px,ox,oy)+'" fill="#143b33" stroke="#7fae93" stroke-width="3"/>',
    '<polyline points="'+rows.slice(at-1500,at+1).filter((_,i)=>i%4===0).map(r=>n1(ox+px*r[1])+','+n1(oy+px*r[3])).join(' ')+'" stroke="'+mint+'" stroke-width="1.1" opacity=".26"/>',
    ...p.slice(0,span).map((q,i)=>changed.some(([j])=>j===i)?'':'<circle cx="'+n1(q[0])+'" cy="'+n1(q[1])+'" r="1.35" fill="'+mint+'"/>'),
    ...changed.map(([i])=>'<circle cx="'+n1(p[i][0])+'" cy="'+n1(p[i][1])+'" r="6.5" fill="'+gold+'"/>'),
    '<g transform="translate('+n1(bx)+' '+n1(by)+') rotate('+face+') scale(1.35)">',
    '<path d="M-8 0C-22-7-32 7-44 2S-56-4-60 0" stroke="'+mint+'" stroke-width="4"/>',
    '<ellipse rx="13" ry="10" fill="url(#skin)"/><circle cx="7" cy="-5.5" r="2.1" fill="#163b33"/><circle cx="7" cy="5.5" r="2.1" fill="#163b33"/></g>',
    '</svg>',''].filter(Boolean).join('\n'));
}

// 256 ponds. Each holds three recorded minutes, the length of one full practice swim.
{
  const folders=['day-cp2-actor-3320.bin','day-cp2-3320-s8'].map(f=>join(swim,f,'traces'));
  const swims=folders.flatMap(f=>readdirSync(f).filter(x=>x.endsWith('.csv')).sort().map(x=>join(f,x)));
  assert.equal(swims.length,32);
  const pieces=swims.map(file=>{
    const rows=load(file), step=Math.floor((rows.length-226)/8);
    assert(step>225,file);
    return Array.from({length:8},(_,k)=>rows.slice(k*step,k*step+226).filter((_,i)=>i%9===0));
  });
  const paths=Array.from({length:256},(_,i)=>pieces[(i*13)%32][Math.floor(i/32)]);
  for(const [name,cols] of [['learn-ponds',32],['learn-ponds-tall',16]]) {
    const cw=49,ch=35,R=25.5,W=cols*cw,H=256/cols*ch;
    save(name,['<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" viewBox="0 0 '+W+' '+H+'" fill="none" stroke-linejoin="round" stroke-linecap="round">',
      '<title>256 small ponds, each with a different recorded swim path</title>',
      '<defs><polygon id="p" points="'+shore(R,0,0)+'" fill="#1f5145"/></defs>',
      ...paths.map((path,i)=>{
        const cx=(i%cols+.5)*cw,cy=(Math.floor(i/cols)+.5)*ch;
        const d=path.map(r=>n1(r[1]*R)+' '+n1(r[3]*R)).join(' '), end=path.at(-1);
        return '<g transform="translate('+cx+' '+cy+')"><use href="#p" xlink:href="#p"/><path d="M'+d+'" stroke="'+mint+'" stroke-width="1.35"/><circle cx="'+n1(end[1]*R)+'" cy="'+n1(end[3]*R)+'" r="2.3" fill="'+gold+'"/></g>';
      }),'</svg>',''].join('\n'));
  }
}

// Illustrations, drawn inside the page so they use its type and colors.
const text=(x,y,s,c='',anchor='middle')=>'<text'+(c?' class="'+c+'"':'')+' x="'+x+'" y="'+y+'" text-anchor="'+anchor+'">'+s+'</text>';
const spot=(x,y,r=8)=>'<circle class="spot" cx="'+x+'" cy="'+y+'" r="'+r+'"/>';
const arrow=(x,y,a,c='')=>'<path class="head'+(c?' '+c:'')+'" d="M-7-7L1 0-7 7" transform="translate('+x+' '+y+') rotate('+a+')"/>';
const loopWide=()=>[
  '<svg class="wide" viewBox="0 0 1080 420" aria-hidden="true">',
  '<path class="act" d="M540 210C470 110 400 60 330 60C240 60 190 130 190 210C190 290 240 360 330 360C400 360 470 310 540 210"/>',
  '<path class="learn" d="M540 210C610 110 680 60 750 60C840 60 890 130 890 210C890 290 840 360 750 360C680 360 610 310 540 210"/>',
  arrow(437,102,-145),arrow(222,315,56),arrow(449,311,-40),arrow(643,102,-35,'gold'),arrow(858,315,124,'gold'),arrow(631,311,-140,'gold'),
  '<circle class="comet" r="7"/>',
  spot(330,60),spot(190,210),spot(330,360),spot(750,60),spot(890,210),spot(750,360),
  '<circle class="hub" cx="540" cy="210" r="15"/>',
  text(540,136,'Network','name'),
  text(330,200,'Acting','title'),text(330,230,'every 0.8 seconds','sub'),
  text(750,200,'Learning','title'),text(750,230,'after each round','sub'),
  text(330,18,'Choice','name'),text(330,40,'a heading and a speed','sub'),
  text(168,204,'Body and water','name','end'),text(168,227,'the tail pushes','sub','end'),
  text(330,392,'Senses','name'),text(330,414,'bank, motion, memory, food','sub'),
  text(750,18,'Record','name'),text(750,40,'what it saw, did and scored','sub'),
  text(912,204,'Critics','name','start'),text(912,227,'better than expected?','sub','start'),
  text(750,392,'Update','name'),text(750,414,'a small nudge','sub'),
  '</svg>'].join('');
const loopTall=()=>[
  '<svg class="tall" viewBox="0 0 360 700" aria-hidden="true">',
  '<path class="act" d="M180 350C80 290 30 220 30 150C30 70 90 22 180 22C270 22 330 70 330 150C330 220 280 290 180 350"/>',
  '<path class="learn" d="M180 350C80 410 30 480 30 550C30 630 90 678 180 678C270 678 330 630 330 550C330 480 280 410 180 350"/>',
  arrow(82,276,-129),arrow(72,55,-43),arrow(278,276,129),arrow(82,424,129,'gold'),arrow(72,645,43,'gold'),arrow(278,424,-129,'gold'),
  '<circle class="comet" r="7"/>',
  spot(30,150),spot(180,22),spot(330,150),spot(30,550),spot(180,678),spot(330,550),
  '<circle class="hub" cx="180" cy="350" r="14"/>',
  text(204,356,'Network','name','start'),
  text(180,56,'Body and water','name'),text(180,77,'the tail pushes','sub'),
  text(48,148,'Choice','name','start'),text(48,169,'heading, speed','sub','start'),
  text(312,148,'Senses','name','end'),text(312,169,'bank, food','sub','end'),
  text(180,232,'Acting','title'),text(180,258,'every 0.8 seconds','sub'),
  text(180,452,'Learning','title'),text(180,478,'after each round','sub'),
  text(48,548,'Record','name','start'),text(48,569,'saw, did, scored','sub','start'),
  text(312,548,'Update','name','end'),text(312,569,'a small nudge','sub','end'),
  text(180,634,'Critics','name'),text(180,655,'better than expected?','sub'),
  '</svg>'].join('');

const headings=[-90,-45,-20,0,20,45,90], before=[.05,.10,.16,.30,.21,.12,.06], picked=4;
assert(Math.abs(before.reduce((a,b)=>a+b)-1)<1e-9);
const ray=p=>{const r=34+720*p,h=7.5*Math.PI/180,s=Math.sin(h),c=Math.cos(h);return 'M'+n1(-34*s)+' '+n1(-34*c)+'L'+n1(-r*s)+' '+n1(-r*c)+'A'+n1(r)+' '+n1(r)+' 0 0 1 '+n1(r*s)+' '+n1(-r*c)+'L'+n1(34*s)+' '+n1(-34*c)+'Z'};
const after=gain=>before.map((p,i)=>i===picked?p*(1+gain):p*(1-before[picked]*(1+gain))/(1-before[picked]));
const fan=()=>[
  '<svg class="fan" viewBox="0 0 560 330" role="img" aria-label="Seven possible headings fan out from the tadpole. Longer wedges are likelier choices. One, a gentle right turn, is highlighted as the choice it made." data-before="'+JSON.stringify(before)+'" data-picked="'+picked+'">',
  '<g transform="translate(280 285)">',
  ...headings.map((a,i)=>'<g transform="rotate('+a+')"><path class="ray'+(i===picked?' picked':'')+'" d="'+ray(after(.2)[i])+'"/><path class="ghost" d="'+ray(before[i])+'"/></g>'),
  '<path class="tail" d="M0 10C-7 18 7 26 1 38"/><ellipse class="body" rx="12" ry="15"/><circle class="eye" cx="-6" cy="-7" r="2.4"/><circle class="eye" cx="6" cy="-7" r="2.4"/></g>',
  text(280,20,'straight on','sub'),text(130,290,'90° left','sub','end'),text(430,290,'90° right','sub','start'),
  '</svg>'].join('');

const wave=(length,amplitude,period,at)=>{ // a steady tail beat
  let d='M'+at(0,0).join(' ');
  for(let s=0;s<length;s+=period/2) {const side=(s/(period/2))%2?-1:1;d+='Q'+at(s+period/4,side*amplitude*2).join(' ')+' '+at(s+period/2,0).join(' ')}
  return '<path class="swim" d="'+d+'"/>';
};
const timeWide=()=>{
  const out=['<svg class="wide" viewBox="0 0 1080 280" aria-hidden="true">',
    text(0,66,'The tadpole you see','name','start'),text(0,90,'on the processor','sub','start'),
    text(0,206,'The learner','name','start'),text(0,230,'on your graphics card','sub','start'),
    wave(840,9,40,(s,o)=>[230+s,66+o])];
  for(const [i,x] of [230,510,790].entries()) out.push(
    '<path class="tell" d="M'+x+' 84V186"/>',arrow(x,190,90,'dim'),
    '<path class="practice" d="M'+(x+8)+' 205H'+(x+172)+'"/><path class="update" d="M'+(x+186)+' 205H'+(x+246)+'"/>',
    '<path class="send" d="M'+(x+262)+' 205V88"/>',arrow(x+262,82,-90,'gold'),
    text(x+90,238,i?'Practice':'Practice in 256 ponds',i?'sub':'name'),text(x+216,238,'Update',i?'sub':'name'));
  out.push(text(242,128,'Where it is and','sub','start'),text(242,149,'where the pellets are','sub','start'),
    text(480,24,'New food network','name'),'</svg>');
  return out.join('');
};
const timeTall=()=>{
  const out=['<svg class="tall" viewBox="0 0 360 650" aria-hidden="true">',
    text(0,18,'The tadpole you see','name','start'),text(0,40,'on the processor','sub','start'),
    text(360,18,'The learner','name','end'),text(360,40,'on your graphics card','sub','end'),
    wave(560,8,40,(s,o)=>[24+o,64+s])];
  for(const [i,y] of [76,266,456].entries()) out.push(
    '<path class="tell" d="M42 '+y+'H318"/>',arrow(322,y,0,'dim'),
    '<path class="practice" d="M336 '+(y+6)+'V'+(y+92)+'"/><path class="update" d="M336 '+(y+106)+'V'+(y+142)+'"/>',
    '<path class="send" d="M336 '+(y+158)+'H46"/>',arrow(40,y+158,180,'gold'),
    text(320,y+55,i?'Practice':'Practice in 256 ponds',i?'sub':'name','end'),text(320,y+130,'Update',i?'sub':'name','end'));
  out.push(text(46,98,'Where it is and where the pellets are','sub','start'),text(46,224,'New food network','name','start'),'</svg>');
  return out.join('');
};

// Side view at two drawing units per millimeter. The head, tail, pellets and bite reach share that scale.
const depth=()=>{
  const y=mm=>20+2*mm, x=170;
  const pellet=(px,mm,name)=>'<path class="fall" d="M'+px+' '+y(4)+'V'+y(mm-5)+'"/><circle class="pellet" cx="'+px+'" cy="'+y(mm)+'" r="4"/>'+text(px+13,y(mm)+6,name,'name','start');
  return ['<svg class="depth" viewBox="0 0 480 404" role="img" aria-label="Side view of the pond, 180 millimeters deep. The tadpole swims at 72 millimeters and can bite within 15 millimeters. Pellet A rests above that reach, B rests inside it and C has sunk below it.">',
    '<rect class="water" x="62" y="'+y(0)+'" width="418" height="360"/><rect class="reach" x="62" y="'+y(57)+'" width="418" height="60"/>',
    '<path class="surface" d="M62 '+y(0)+'H480"/><path class="bed" d="M62 '+y(180)+'H480V404H62Z"/>',
    ...[[0,'0'],[57,'57'],[87,'87'],[180,'180']].map(([mm,s])=>text(52,y(mm)+6,s,'sub','end')),
    '<path class="tail" d="M'+(x-18)+' '+y(72)+'c-26-9-44 9-66 2s-20-4-24-2"/><circle class="body" cx="'+x+'" cy="'+y(72)+'" r="22"/><circle class="eye" cx="'+(x+11)+'" cy="'+(y(72)-6)+'" r="3.2"/>',
    '<circle class="bite" cx="'+x+'" cy="'+y(72)+'" r="30"/>',
    pellet(270,28,'A'),pellet(345,78,'B'),pellet(420,132,'C'),'</svg>'].join('');
};

const file='website/dist/how-it-learns.html';
let html=source(file).replaceAll('\r\n','\n'); const was=html;
for(const [name,art] of [['loop',loopWide()+loopTall()],['fan',fan()],['time',timeWide()+timeTall()],['depth',depth()]]) {
  const region=new RegExp('<!-- '+name+' -->.*?<!-- /'+name+' -->','s');
  assert(region.test(html),name);
  html=html.replace(region,()=>'<!-- '+name+' -->'+art+'<!-- /'+name+' -->');
}
if(mode==='--write') writeFileSync(file,html); else assert.equal(html,was,'Run with --write to update the page drawings');
console.log('How it learns drawings match.');

// Draws one hour-long swim on the pond outline and prints straight/turn statistics.
const fs = require('fs');
const [trace, out, title] = process.argv.slice(2);
const rows = fs.readFileSync(trace, 'utf8').trim().split('\n').slice(1).map(l => l.split(',').map(Number));
const RX = .88, RZ = .60, FX = .46, FZ = .31, depth = -rows[0][2];
const edge = a => 1 + .022*Math.sin(a*3+.8) + .014*Math.cos(a*5-.4) + .009*Math.sin(a*7);
const quint = t => t*t*t*(t*(t*6-15)+10);
let tq = 0; { const target = 1 - depth/.18; let lo=0, hi=1; for (let i=0;i<60;i++){const m=(lo+hi)/2; quint(m)<target?lo=m:hi=m;} tq=lo; }
const W = 1100, H = 860, S = 540, cx = W/2, cy = 440;
const P = (x, z) => [cx + x*S, cy + z*S];
function ring(frac) { let d=''; for (let i=0;i<=240;i++){ const a=2*Math.PI*i/240, c=Math.cos(a), s=Math.sin(a), e=edge(a);
  const f = 1/(Math.hypot(c*RX/FX, s*RZ/FZ)*e); const r = frac==='flat'? f : frac==='depth'? f+tq*(1-f) : 1;
  const [px,py]=P(c*RX*e*r, s*RZ*e*r); d+=(i?'L':'M')+px.toFixed(1)+' '+py.toFixed(1);} return d+'Z'; }
// Statistics from positions sampled every 0.8 s.
let straightTime=0, gentle=0, hard=0, longest=0, run=0, total=0, actStraight=0;
const hdg = [];
for (let i=1;i<rows.length;i++) hdg.push(Math.atan2(rows[i][3]-rows[i-1][3], rows[i][1]-rows[i-1][1]));
// heading change over 4 s windows (5 samples) to smooth out the tail beat
for (let i=5;i<hdg.length;i++){ let d=hdg[i]-hdg[i-5]; d=Math.atan2(Math.sin(d),Math.cos(d)); const rate=Math.abs(d*180/Math.PI)/4;
  const step=Math.hypot(rows[i+1][1]-rows[i][1], rows[i+1][3]-rows[i][3]); total+=.8;
  if (rate<1.5){straightTime+=.8; run+=step; longest=Math.max(longest,run);} else {run=0; rate<5?gentle+=.8:hard+=.8;} }
for (const r of rows) if (r[4]%5===2) actStraight++;
const dist = rows.slice(1).reduce((s,r,i)=>s+Math.hypot(r[1]-rows[i][1], r[3]-rows[i][3]),0);
const pct = x => (100*x/total).toFixed(0);
// path coloured by time
let segs='';
for (let i=1;i<rows.length;i++){ const h=200-160*i/rows.length; const [a,b]=P(rows[i-1][1],rows[i-1][3]), [c,d]=P(rows[i][1],rows[i][3]);
  segs+=`<line x1="${a.toFixed(1)}" y1="${b.toFixed(1)}" x2="${c.toFixed(1)}" y2="${d.toFixed(1)}" stroke="hsl(${h.toFixed(0)},75%,62%)"/>`; }
const [sx,sy]=P(rows[0][1],rows[0][3]), [ex,ey]=P(rows.at(-1)[1],rows.at(-1)[3]);
const minutes=(rows.at(-1)[0]/60).toFixed(0), cells=rows.at(-1)[6];
const svg = `<svg xmlns="http://www.w3.org/2000/svg" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}">
<rect width="100%" height="100%" fill="#16221d"/>
<path d="${ring('shore')}" fill="#1f4a40" stroke="#9fd8c4" stroke-width="2"/>
<path d="${ring('depth')}" fill="none" stroke="#9fd8c4" stroke-opacity=".35" stroke-dasharray="6 6"/>
<g stroke-width="1.6" stroke-linecap="round" opacity=".9">${segs}</g>
<circle cx="${sx}" cy="${sy}" r="7" fill="#fff"/><circle cx="${ex}" cy="${ey}" r="7" fill="none" stroke="#fff" stroke-width="2.5"/>
<text x="30" y="44" fill="#e8f5ef" font-family="Segoe UI" font-size="26" font-weight="600">${title}</text>
<text x="30" y="74" fill="#b9d3c8" font-family="Segoe UI" font-size="17">${minutes} simulated minutes at ${(depth*1000).toFixed(0)} mm depth · ${(dist).toFixed(1)} m swum · ${cells} pond cells visited · no bank stops</text>
<text x="30" y="${H-58}" fill="#b9d3c8" font-family="Segoe UI" font-size="16">Straight (turning under 1.5°/s): ${pct(straightTime)}% of the time · gentle turns: ${pct(gentle)}% · hard turns: ${pct(hard)}% · longest straight stretch: ${(longest*1000).toFixed(0)} mm</text>
<text x="30" y="${H-30}" fill="#8fb0a3" font-family="Segoe UI" font-size="15">Line colour runs from blue (start, filled dot) through green to orange (end, ring). Solid outline: water's edge. Dashed: where the bed is as deep as the swimmer.</text>
</svg>`;
fs.writeFileSync(out, svg);
console.log(JSON.stringify({straight:pct(straightTime),gentle:pct(gentle),hard:pct(hard),longest_mm:(longest*1000).toFixed(0),dist_m:dist.toFixed(2),cells,straight_actions:(100*actStraight/rows.length).toFixed(0)}));

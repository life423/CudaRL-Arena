// Swim-path diagrams from whole-pond evaluator traces (SVG; render to PNG with a browser).
// usage: node draw-paths.js OUTDIR NEW_DIR OLD_DIR
const fs = require('fs'), path = require('path');
const [outDir, newDir, oldDir] = process.argv.slice(2);
const RX = .88, RZ = .60, FX = .46, FZ = .31;
const BG = '#13201b', WATER = '#1d4239', RIM = '#8fcfb9', INK = '#eaf5ef', SUB = '#a9c6ba', FAINT = '#6f8f83';
const C_STRAIGHT = '#ffd36e', C_GENTLE = '#5fc7b0', C_HARD = '#e07a6a';
const FONT = 'Segoe UI, Arial, sans-serif';
const edge = a => 1 + .022*Math.sin(a*3+.8) + .014*Math.cos(a*5-.4) + .009*Math.sin(a*7);
const quint = t => t*t*t*(t*(t*6-15)+10);

function load(file) {
  const rows = fs.readFileSync(file, 'utf8').trim().split('\n').slice(1).map(l => l.split(',').map(Number));
  const pts = rows.map(r => ({t: r[0], x: r[1], z: r[3], depth: -r[2], cells: r[6]}));
  // turn rate from heading change over a 4 s window (smooths the tail beat)
  const hd = []; for (let i = 1; i < pts.length; i++) hd.push(Math.atan2(pts[i].z - pts[i-1].z, pts[i].x - pts[i-1].x));
  for (let i = 0; i < pts.length; i++) {
    const a = Math.max(0, Math.min(hd.length - 1, i - 3)), b = Math.min(hd.length - 1, a + 5);
    let d = hd[b] - hd[a]; d = Math.atan2(Math.sin(d), Math.cos(d));
    pts[i].rate = Math.abs(d * 180 / Math.PI) / ((b - a) * .8 || 1);
  }
  const runs = []; let run = 0, dist = 0, sTime = 0, gTime = 0, hTime = 0;
  for (let i = 1; i < pts.length; i++) {
    const step = Math.hypot(pts[i].x - pts[i-1].x, pts[i].z - pts[i-1].z); dist += step;
    const r = pts[i].rate;
    if (r < 1.5) { sTime++; run += step; } else { if (run > 0) runs.push(run); run = 0; r < 5 ? gTime++ : hTime++; }
  }
  if (run > 0) runs.push(run);
  const n = pts.length - 1;
  return {pts, dist, runs, straight: sTime / n, gentle: gTime / n, hard: hTime / n,
          longest: Math.max(0, ...runs), minutes: pts.at(-1).t / 60, cells: pts.at(-1).cells, depth: pts[0].depth};
}
const kind = r => r < 1.5 ? C_STRAIGHT : r < 5 ? C_GENTLE : C_HARD;

function pond(cx, cy, S, depth) {
  let tq = 0; { const target = 1 - depth / .18; let lo = 0, hi = 1; for (let i = 0; i < 60; i++) { const m = (lo+hi)/2; quint(m) < target ? lo = m : hi = m; } tq = lo; }
  const ring = which => { let d = ''; for (let i = 0; i <= 240; i++) { const a = 2*Math.PI*i/240, c = Math.cos(a), s = Math.sin(a), e = edge(a);
    const f = 1 / (Math.hypot(c*RX/FX, s*RZ/FZ) * e), r = which ? f + tq*(1-f) : 1;
    d += (i ? 'L' : 'M') + (cx + c*RX*e*r*S).toFixed(1) + ' ' + (cy + s*RZ*e*r*S).toFixed(1); } return d + 'Z'; };
  return `<path d="${ring(0)}" fill="${WATER}" stroke="${RIM}" stroke-width="2"/>
<path d="${ring(1)}" fill="none" stroke="${RIM}" stroke-opacity=".3" stroke-dasharray="5 6"/>`;
}
function route(d, cx, cy, S, colour, width = 1.7) {
  let s = ''; const p = d.pts;
  for (let i = 1; i < p.length; i++)
    s += `<line x1="${(cx+p[i-1].x*S).toFixed(1)}" y1="${(cy+p[i-1].z*S).toFixed(1)}" x2="${(cx+p[i].x*S).toFixed(1)}" y2="${(cy+p[i].z*S).toFixed(1)}" stroke="${colour(i/p.length, p[i])}"/>`;
  const a = p[0], b = p.at(-1);
  return `<g stroke-width="${width}" stroke-linecap="round">${s}</g>
<circle cx="${cx+a.x*S}" cy="${cy+a.z*S}" r="6.5" fill="#fff"/><circle cx="${cx+b.x*S}" cy="${cy+b.z*S}" r="6.5" fill="none" stroke="#fff" stroke-width="2.5"/>`;
}
const timeColour = f => `hsl(${(200 - 170*f).toFixed(0)},78%,63%)`;
const text = (x, y, s, size, fill = INK, weight = 400, anchor = 'start') =>
  `<text x="${x}" y="${y}" fill="${fill}" font-family="${FONT}" font-size="${size}" font-weight="${weight}" text-anchor="${anchor}">${String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")}</text>`;
const svg = (w, h, body) => `<svg xmlns="http://www.w3.org/2000/svg" width="${w}" height="${h}" viewBox="0 0 ${w} ${h}"><rect width="100%" height="100%" fill="${BG}"/>${body}</svg>`;
const pct = x => Math.round(100 * x) + '%';
const mm = x => Math.round(1000 * x) + ' mm';
function legend(x, y, items) { return items.map(([c, l], i) => `<rect x="${x + i*190}" y="${y-11}" width="26" height="5" rx="2.5" fill="${c}"/>` + text(x + 34 + i*190, y - 4, l, 15, SUB)).join(''); }
function stats(x, y, d) {
  const cells = [['Swum', d.dist.toFixed(1) + ' m'], ['Pond cells', d.cells], ['Straight', pct(d.straight)], ['Longest straight', mm(d.longest)]];
  return cells.map(([k, v], i) => text(x + i*150, y, v, 24, INK, 600) + text(x + i*150, y + 22, k, 13, SUB)).join('');
}

const fresh = load(path.join(newDir, 'traces', 'endurance_godot_rest.csv'));
const old = load(path.join(oldDir, 'traces', 'endurance_godot_rest.csv'));
const files = {};

// 1. One hour, coloured by time
{ const W = 1200, H = 900, S = 580, cx = W/2, cy = 470;
  files['1-one-hour-by-time'] = svg(W, H, text(40, 54, 'One hour in the pond', 30, INK, 650) +
    text(40, 84, `Whole-pond chooser 2300 · same start as the Godot view · ${Math.round(fresh.depth*1000)} mm deep · no bank stops`, 17, SUB) +
    pond(cx, cy, S, fresh.depth) + route(fresh, cx, cy, S, f => timeColour(f)) +
    `<defs><linearGradient id="g"><stop offset="0" stop-color="${timeColour(0)}"/><stop offset=".5" stop-color="${timeColour(.5)}"/><stop offset="1" stop-color="${timeColour(1)}"/></linearGradient></defs>` +
    `<rect x="40" y="${H-62}" width="240" height="8" rx="4" fill="url(#g)"/>` + text(40, H-34, '0 min (filled dot)', 14, SUB) + text(280, H-34, '60 min (ring)', 14, SUB, 400, 'end') +
    stats(560, H-58, fresh)); }

// 2. Straight vs turning
{ const W = 1200, H = 900, S = 580, cx = W/2, cy = 470;
  files['2-straight-vs-turning'] = svg(W, H, text(40, 54, 'Where it swims straight, and where it turns', 30, INK, 650) +
    text(40, 84, 'The same hour, coloured by how fast the heading changes (averaged over 4 s)', 17, SUB) +
    pond(cx, cy, S, fresh.depth) + route(fresh, cx, cy, S, (f, p) => kind(p.rate), 2) +
    legend(40, H-40, [[C_STRAIGHT, 'Straight  < 1.5°/s'], [C_GENTLE, 'Gentle turn  1.5–5°/s'], [C_HARD, 'Hard turn  > 5°/s']]) +
    text(W-40, H-44, `${pct(fresh.straight)} straight · ${pct(fresh.gentle)} gentle · ${pct(fresh.hard)} hard`, 18, INK, 600, 'end')); }

// 3. Old vs new, side by side
{ const W = 1600, H = 820, S = 400, cy = 420;
  const panel = (d, cx, title, sub) => text(cx - 350, 140, title, 24, INK, 650) + text(cx - 350, 166, sub, 15, SUB) +
    pond(cx, cy + 20, S, d.depth) + route(d, cx, cy + 20, S, (f, p) => kind(p.rate), 1.6) + stats(cx - 350, H - 70, d);
  files['3-old-vs-new'] = svg(W, H, text(40, 54, 'Old chooser vs new chooser, one hour each', 30, INK, 650) +
    text(40, 84, 'Same start, same motor 88, same depth. Colours as in the straight/turn map.', 17, SUB) +
    panel(old, 410, 'Before: appended-16', 'The chooser Godot used until today') +
    panel(fresh, 1190, 'Now: whole-pond 2300', 'Installed in Godot today') +
    `<line x1="800" y1="130" x2="800" y2="${H-40}" stroke="${FAINT}" stroke-opacity=".4"/>` +
    legend(560, 110, [[C_STRAIGHT, 'Straight'], [C_GENTLE, 'Gentle turn'], [C_HARD, 'Hard turn']])); }

// 4. Turn-rate distribution and straight-run lengths
{ const W = 1400, H = 760;
  const hist = (d, bins) => { const h = new Array(bins.length - 1).fill(0); for (const p of d.pts) { for (let i = 0; i < h.length; i++) if (p.rate >= bins[i] && p.rate < bins[i+1]) { h[i]++; break; } } const n = d.pts.length; return h.map(v => v / n); };
  const rateBins = [0, 1.5, 3, 4.5, 6, 7.5, 9, 99];
  const rateLabels = ['0–1.5', '1.5–3', '3–4.5', '4.5–6', '6–7.5', '7.5–9', '9+'];
  const runBins = [0, .02, .05, .1, .2, .4, 9];
  const runLabels = ['< 2 cm', '2–5', '5–10', '10–20', '20–40', '40 cm+'];
  const runShare = (d) => { const tot = d.runs.reduce((a, b) => a + b, 0) || 1; const h = new Array(runBins.length - 1).fill(0);
    for (const r of d.runs) for (let i = 0; i < h.length; i++) if (r >= runBins[i] && r < runBins[i+1]) { h[i] += r / d.dist; break; } return h; };
  const chart = (x, y, w, h, title, sub, labels, a, b, unit) => {
    const max = Math.max(...a, ...b, .05), bw = w / labels.length;
    let s = text(x, y - 46, title, 22, INK, 650) + text(x, y - 22, sub, 14, SUB);
    for (let g = 0; g <= 4; g++) { const gy = y + h - h * g / 4; s += `<line x1="${x}" y1="${gy}" x2="${x+w}" y2="${gy}" stroke="${FAINT}" stroke-opacity=".25"/>` + text(x - 8, gy + 4, Math.round(100 * max * g / 4) + '%', 12, FAINT, 400, 'end'); }
    labels.forEach((l, i) => { const bx = x + i * bw;
      const ha = h * a[i] / max, hb = h * b[i] / max;
      s += `<rect x="${bx + bw*.14}" y="${y + h - ha}" width="${bw*.34}" height="${ha}" rx="3" fill="${FAINT}"/>`;
      s += `<rect x="${bx + bw*.52}" y="${y + h - hb}" width="${bw*.34}" height="${hb}" rx="3" fill="${C_STRAIGHT}"/>`;
      s += text(bx + bw/2, y + h + 22, l, 13, SUB, 400, 'middle'); });
    return s + text(x + w/2, y + h + 46, unit, 13, FAINT, 400, 'middle');
  };
  files['4-turning-and-straight-runs'] = svg(W, H, text(40, 54, 'How much it turns', 30, INK, 650) +
    text(40, 84, 'Grey: old appended-16 chooser · Gold: new whole-pond 2300 · one hour each from the Godot start', 17, SUB) +
    chart(90, 210, 560, 400, 'Share of time at each turn rate', 'Left-most bar is straight swimming', rateLabels, hist(old, rateBins), hist(fresh, rateBins), 'heading change, degrees per second') +
    chart(790, 210, 560, 400, 'Distance swum in straight runs of each length', 'Longer runs further right; the goal is to move weight there', runLabels, runShare(old), runShare(fresh), 'length of the straight run') ); }

for (const [k, v] of Object.entries(files)) fs.writeFileSync(path.join(outDir, k + '.svg'), v);
console.log(JSON.stringify({new: {straight: fresh.straight, longest: fresh.longest, dist: fresh.dist}, old: {straight: old.straight, longest: old.longest, dist: old.dist, cells: old.cells}}));

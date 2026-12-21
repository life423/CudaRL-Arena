// Detects racetrack laps vs crossings in evaluator traces (positions every 0.8 s).
// For each trace: share of time in the pond's central region (inside half the
// water radii), center crossings per hour (chords that pass through the centre
// region from one side of the pond to the other), net winding (signed laps per
// hour around the pond centre; a racetrack runs one way) and heading diversity.
// Usage: node laps.js DIR [DIR...]
const fs = require('fs'), path = require('path');
const RX = .88, RZ = .60;
for (const dir of process.argv.slice(2)) {
  const tdir = path.join(dir, 'traces'); const out = []; const rec = [];
  for (const f of fs.readdirSync(tdir)) {
    const r = fs.readFileSync(path.join(tdir, f), 'utf8').trim().split('\n').slice(1).map(l => l.split(',').map(Number));
    if (r.length < 50) continue;
    const hours = r.at(-1)[0] / 3600;
    let centre = 0, crossings = 0, wind = 0, turn = 0, ph = null, inside = false, entry = null;
    const bins = new Array(12).fill(0);
    for (let i = 0; i < r.length; ++i) {
      const x = r[i][1] / RX, z = r[i][3] / RZ, rad = Math.hypot(x, z);
      const isIn = rad < .5;
      if (isIn) ++centre;
      if (isIn && !inside) entry = Math.atan2(z, x);           // entered the centre from this side
      if (!isIn && inside && entry !== null) {                    // left: count if it exits on the far side
        let d = Math.atan2(z, x) - entry; d = Math.abs(Math.atan2(Math.sin(d), Math.cos(d)));
        if (d > 2 * Math.PI / 3) ++crossings;
      }
      inside = isIn;
      if (i) {
        let a = Math.atan2(z, x) - Math.atan2(r[i-1][3] / RZ, r[i-1][1] / RX);
        wind += Math.atan2(Math.sin(a), Math.cos(a));
        const h = Math.atan2(r[i][3] - r[i-1][3], r[i][1] - r[i-1][1]);
        if (ph !== null) { const dh = h - ph; turn += Math.atan2(Math.sin(dh), Math.cos(dh)); } ph = h;
        bins[Math.floor(((h + Math.PI) / (2 * Math.PI)) * 12) % 12]++;
      }
    }
    const n = bins.reduce((a, b) => a + b, 0), ent = -bins.reduce((s, b) => b ? s + b / n * Math.log(b / n) : s, 0) / Math.log(12);
    // Path recurrence in either direction: share of samples within 5 cm of where it
    // was 20-120 s earlier (small loops) or 120-360 s earlier (laps).
    const near = (i, lo, hi) => { for (let j = Math.max(0, i - hi); j <= i - lo; ++j) { const dx = r[i][1] - r[j][1], dz = r[i][3] - r[j][3]; if (dx * dx + dz * dz < .0025) return true; } return false; };
    let loop = 0, lap = 0;
    for (let i = 0; i < r.length; ++i) { if (near(i, 25, 150)) ++loop; if (near(i, 150, 450)) ++lap; }
    rec.push([loop / r.length, lap / r.length]);
    out.push({f, hours, centre: centre / r.length, cross: crossings / hours, wind: wind / (2 * Math.PI) / hours, turn: turn / (2 * Math.PI) / hours, ent});
  }
  const avg = k => out.reduce((s, o) => s + o[k], 0) / out.length;
  console.log(`${path.basename(dir)}: centre time ${(100*avg('centre')).toFixed(1)}% | centre crossings ${avg('cross').toFixed(1)}/h | net laps ${out.map(o => o.wind.toFixed(1)).join(' ')} per hour | net turns ${out.map(o => o.turn.toFixed(1)).join(' ')} per hour | heading spread ${avg('ent').toFixed(2)} | re-swum path: small loops ${(100 * rec.reduce((s, x) => s + x[0], 0) / rec.length).toFixed(0)}% laps ${(100 * rec.reduce((s, x) => s + x[1], 0) / rec.length).toFixed(0)}%`);
}

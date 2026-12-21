// Chooser vs motor turn bias from heading-commit evaluator traces.
// Requested: count and total degrees of left (+) and right (-) offsets picked.
// Achieved: course change over the 8 s after each pick, per side.
// Usage: node turn-bias.js DIR
const fs = require('fs'), path = require('path');
const offs = [-90, -45, -20, 0, 20, 45, 90];
const dir = process.argv[2], t = path.join(dir, 'traces');
const S = {L: {n: 0, deg: 0, got: [], n90: 0}, R: {n: 0, deg: 0, got: [], n90: 0}}; let holds = 0, total = 0;
for (const f of fs.readdirSync(t)) {
  const r = fs.readFileSync(path.join(t, f), 'utf8').trim().split('\n').slice(1).map(l => l.split(',').map(Number));
  const hd = i => Math.atan2(r[i + 1][3] - r[i - 1][3], r[i + 1][1] - r[i - 1][1]);
  for (let i = 1; i + 12 < r.length; ++i) {
    const o = offs[r[i][4] % 7]; ++total;
    if (!o) { ++holds; continue; }
    let clean = true; for (let k = Math.max(1, i - 10); k <= i + 10; ++k) if (k != i && offs[r[k][4] % 7]) clean = false;
    if (!clean) continue; // only isolated picks: no other turn in the next 8 s
    const s = o > 0 ? S.L : S.R; ++s.n; s.deg += Math.abs(o); if (Math.abs(o) == 90) ++s.n90;
    let d = hd(i + 10) - hd(i); d = Math.atan2(Math.sin(d), Math.cos(d)) * 180 / Math.PI;
    s.got.push(d / o); // fraction of the requested change achieved in 8 s (sign-correct = positive)
  }
}
const med = a => { const b = [...a].sort((x, y) => x - y); return b[b.length >> 1]; };
console.log(`${path.basename(dir)}: holds ${(100 * holds / total).toFixed(0)}% | left picks ${S.L.n} (${S.L.deg} deg, ${S.L.n90} x90) right picks ${S.R.n} (${S.R.deg} deg, ${S.R.n90} x90) | achieved in 8 s: left ${med(S.L.got).toFixed(2)} right ${med(S.R.got).toFixed(2)} of request`);

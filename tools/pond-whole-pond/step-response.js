// Summarise the evaluator's --step traces: for each heading jump, time until the
// course is within 10 degrees, and the speed range while turning, split by side.
// Usage: node step-response.js STEP_DIR [STEP_SECONDS=12]
const fs = require('fs'), path = require('path');
const dir = process.argv[2], period = +(process.argv[3] || 12);
const sides = {left: [], right: []};
for (const f of fs.readdirSync(path.join(dir, 'traces'))) {
  const rows = fs.readFileSync(path.join(dir, 'traces', f), 'utf8').trim().split('\n').slice(1).map(l => l.split(',').map(Number));
  for (let k = 1; ; ++k) {
    const t0 = k * period, w = rows.filter(r => r[0] > t0 && r[0] <= t0 + period);
    if (w.length < 5 || rows[rows.length - 1][0] < t0 + period) break;
    const first = w[0][7];
    const settle = w.find(r => Math.abs(r[7]) < 10);
    const turnRows = settle ? w.filter(r => r[0] <= settle[0]) : w;
    const sp = turnRows.map(r => r[8]);
    (first > 0 ? sides.left : sides.right).push({settle: settle ? settle[0] - t0 : null,
      min: Math.min(...sp), max: Math.max(...sp), mean: sp.reduce((a, b) => a + b, 0) / sp.length});
  }
}
for (const [s, v] of Object.entries(sides)) {
  if (!v.length) continue;
  const ok = v.filter(x => x.settle !== null);
  const avg = (a, k) => a.reduce((t, x) => t + x[k], 0) / Math.max(1, a.length);
  console.log(`${s}: ${v.length} steps, settled ${ok.length}, settle ${avg(ok, 'settle').toFixed(1)} s, speed while turning mean ${avg(v, 'mean').toFixed(1)} min ${avg(v, 'min').toFixed(1)} max ${avg(v, 'max').toFixed(1)} mm/s`);
}

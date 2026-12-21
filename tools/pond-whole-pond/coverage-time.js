// Coverage of reachable water over time, from evaluator traces and the
// reachable_<depth>.csv files (cells where the body fits with the fixed margin).
// Usage: node coverage-time.js DIR   (reports at 1, 6, 12, 24 h and when 95% is reached)
const fs = require('fs'), path = require('path');
const dir = process.argv[2], cell = .05;
const reach = {};
for (const f of fs.readdirSync(dir)) { const m = f.match(/^reachable_(\d+)\.csv$/); if (m) reach[m[1]] = new Set(fs.readFileSync(path.join(dir, f), 'utf8').trim().split(/\r?\n/).slice(1).map(s => s.trim())); }
const cases = {}; for (const l of fs.readFileSync(path.join(dir, 'cases.csv'), 'utf8').trim().split('\n').slice(1)) { const c = l.split(','); cases[c[0]] = {depth: c[1], fault: c[3]}; }
for (const f of fs.readdirSync(path.join(dir, 'traces'))) {
  const name = f.replace(/\.csv$/, ''), c = cases[name]; if (!c || !reach[c.depth]) continue;
  const R = reach[c.depth], seen = new Set(); let t95 = null; const marks = [1, 6, 12, 24], at = {};
  const rows = fs.readFileSync(path.join(dir, 'traces', f), 'utf8').trim().split('\n').slice(1);
  let last = 0;
  for (const l of rows) {
    const r = l.split(',').map(Number); last = r[0];
    const k = `${Math.floor(r[1] / cell + .5)},${Math.floor(r[3] / cell + .5)}`;
    if (R.has(k)) seen.add(k);
    for (const h of marks) if (!(h in at) && r[0] >= h * 3600) at[h] = seen.size / R.size;
    if (t95 === null && seen.size >= .95 * R.size) t95 = r[0] / 3600;
  }
  console.log(`${name} (${c.depth} mm, ${R.size} reachable cells, ${(last / 3600).toFixed(1)} h, fault ${c.fault}): ` +
    marks.filter(h => h in at).map(h => `${h} h ${(100 * at[h]).toFixed(1)}%`).join(' | ') +
    ` | final ${(100 * seen.size / R.size).toFixed(1)}% | 95% ${t95 === null ? 'not reached' : 'at ' + t95.toFixed(1) + ' h'}`);
}

// turn-room.js DIR: for traces of a held swim with one heading request at 12 s,
// report how far the body travels along its original course after the request
// (the room a turn needs) and when the course has turned 80 degrees.
const fs = require('fs'), path = require('path');
const dir = process.argv[2]; const rows = [];
for (const f of fs.readdirSync(dir).filter(f => f.endsWith('.csv'))) {
  const p = fs.readFileSync(path.join(dir, f), 'utf8').split(/\r?\n/).slice(1).filter(Boolean).map(l => l.split(',').map(Number));
  const i0 = p.findIndex(r => r[0] >= 12); if (i0 < 3 || p.length < i0 + 10) continue;
  let ux = p[i0][1] - p[i0 - 3][1], uz = p[i0][3] - p[i0 - 3][3]; const n = Math.hypot(ux, uz); ux /= n; uz /= n;
  let room = 0, t80 = null, speed = 0;
  for (let i = i0; i < p.length; ++i) {
    room = Math.max(room, (p[i][1] - p[i0][1]) * ux + (p[i][3] - p[i0][3]) * uz);
    if (i >= i0 + 2 && t80 === null) {
      const vx = p[i][1] - p[i - 2][1], vz = p[i][3] - p[i - 2][3];
      const c = (vx * ux + vz * uz) / Math.hypot(vx, vz); if (c < Math.cos(80 * Math.PI / 180)) t80 = p[i][0] - 12;
    }
    speed += p[i][8];
  }
  rows.push({ room: room * 1000, t80, speed: speed / (p.length - i0) });
}
const med = a => { const s = a.slice().sort((x, y) => x - y); return s.length ? s[Math.floor(s.length / 2)] : NaN; };
const done = rows.filter(r => r.t80 !== null);
console.log(`cases ${rows.length} | room median ${med(rows.map(r => r.room)).toFixed(0)} mm max ${Math.max(...rows.map(r => r.room)).toFixed(0)} mm | turned 80 deg in ${done.length}/${rows.length}, median ${med(done.map(r => r.t80)).toFixed(1)} s | speed ${med(rows.map(r => r.speed)).toFixed(1)} mm/s`);

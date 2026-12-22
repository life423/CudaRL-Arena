// node tools/pond-site-evidence.mjs <whole-pond-runs> <food-runs> [--write]
import { readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import assert from 'node:assert/strict';

const [swim, food, mode] = process.argv.slice(2);
function rows(file) {
  const [header, ...lines] = readFileSync(file, 'utf8').trim().split(/\r?\n/);
  const fields = header.split(',');
  return lines.map(line => {
    const values = line.split(',');
    assert.equal(values.length, fields.length, file);
    assert.notEqual(line, header, 'Repeated CSV header in ' + file);
    return Object.fromEntries(fields.map((key, i) => [key, values[i]]));
  });
}
function safety(first, second) {
  const cases = [first, second].flatMap(name => {
    const data = rows(join(swim, name, 'cases.csv'));
    assert.equal(new Set(data.map(r => r.case)).size, 16);
    assert.equal(data.length, 16);
    return data;
  });
  assert(cases.every(r => ['0','2'].includes(r.fault) && +r.simulated_s > 0));
  const hours = cases.reduce((n, r) => n + Number(r.simulated_s), 0) / 3600;
  return cases.filter(r => r.fault === '2').length + ' bank stops in ' + hours.toFixed(1) + ' simulated hours';
}
const cp2 = safety('day-cp2-actor-3320.bin', 'day-cp2-3320-s8');
const m18 = safety('day-m18-actor-3130.bin', 'day-m18-3130-s8');
const rounds = rows(join(food, 'reach2/progress.csv'));
const log = readFileSync(join(food, 'reach2.log'), 'utf8').split(/\r?\n/).filter(s => s.startsWith('round '));
assert.equal(rounds.length, 60);
assert.equal(log.length, rounds.length);
const trace = rounds.map((r, i) => {
  const [,round, eaten, weight] = log[i].match(/^round (\d+) .*? eaten (\d+) .*?danger \S+ weight ([\d.]+)/);
  assert.equal(+round, i+1);
  assert.equal(r.round, round);
  assert.equal(r.learning, '1');
  assert.equal(r.pellets_eaten, eaten);
  assert(Number.isFinite(+weight) && +weight >= 0);
  const [, stops, close] = log[i].match(/stops (\d+) .*?close calls (\d+),/);
  assert.equal(stops, r.clearance_stops);
  return [+weight, +eaten, +close, +stops];
});
const weights = trace.map(row => row[0]);
const bins = [0,20,40].map(i => rounds.slice(i,i+20).reduce((sum,r) => sum + Number(r.pellets_eaten),0));
const points = weights.map((v,i) => [i*5,(60-v*58/Math.max(...weights)).toFixed(2)].join(',')).join(' ');
assert.deepEqual(trace[28].slice(1,3), [0,22]);
assert(weights[28] > weights[27]);
// Practice swims last 225 decisions and a round is 16, so ponds restart together.
for (const round of [15,29,43,57]) {
  assert(trace[round-1][2] >= 22 && weights[round-1] > weights[round-2]);
}
assert.deepEqual(trace.flatMap((row,i) => row[2] >= 22 ? [i+1] : []), [1,15,29,43,57]);
assert.match(readFileSync('tools/pond-food/live_train.cu','utf8'),/int episode_decisions = 225;/);
assert.match(readFileSync('tools/pond-food/live_train.cu','utf8'),/constexpr int worlds = 256, decisions = 16/);
const repo = "https://github.com/life423/CudaRL-Arena/blob/68daf4e82afda17c396e5f7aa65afa656b1225b7/";
const chart = [
  '<details class="experiment">',
  '<summary>Explore 60 rounds of GPU training</summary>',
  '<div class="experiment-body">',
  '<div><h3>When is a pellet worth the risk?</h3>',
  '<p>Close calls bunch up at rounds 1, 15, 29, 43 and 57. The practice ponds restart together about every 14 rounds, and swimmers can begin near the bank. From round 15 on, each burst pushed the danger weight up. Move through the rounds to compare.</p>',
  '<figure class="results"><figcaption>Pellets eaten across all practice ponds</figcaption>',
  ...bins.map((n,i) => '<div class="bin"><span>Rounds '+(20*i+1)+'–'+(20*i+20)+'</span><svg aria-hidden="true" viewBox="0 0 '+Math.max(...bins)+' 12" preserveAspectRatio="none"><rect width="'+n+'" height="12"/></svg><strong>'+n+'</strong></div>'),
  '</figure></div>',
  '<div class="trace" data-trace="'+JSON.stringify(trace)+'">',
  '<div class="trace-heading"><label for="round">Danger weight</label><output for="round" id="weight"></output></div>',
  '<svg class="trend" viewBox="0 0 295 60" role="img" aria-label="Danger weight over 60 rounds, starting at '+weights[0]+' and ending at '+weights.at(-1)+'"><polyline points="'+points+'"/><circle r="3" hidden="hidden"/></svg>',
  '<input type="range" id="round" min="1" max="60" value="29" aria-label="Practice round" hidden>',
  '<div class="axis"><span>Round 1</span><span>Round 60</span></div>',
  '<output id="reading" for="round"></output></div></div>',
  '<p>In separate tests without food, CP2-3320 recorded '+cp2+'. The earlier M18-3130 recorded '+m18+'.</p>',
  '<p>These are historical results from one feeding run (reach2) and two sets of swimming trials. They don’t predict how often your creature will eat or stop.</p>',
  '<div class="code-links">Explore the code <a target="_blank" rel="noopener noreferrer" href="'+repo+'tools/pond-food/live_train.cu">Constrained PPO ↗</a><a target="_blank" rel="noopener noreferrer" href="'+repo+'src/nn/gemm.cu">CUDA matrix kernels ↗</a><a target="_blank" rel="noopener noreferrer" href="'+repo+'src/physics/flexible_tail.h">Tail physics ↗</a></div>',
  '</details>'
].join('\n          ');
const path = new URL('../website/dist/index.html', import.meta.url);
const html = readFileSync(path,'utf8').replaceAll('\r\n','\n');
// The last phase before CP2-3320 resumed at 3130. This CSV has no header.
// Column 13 includes attempted physics substeps during warm-up and normal swim.
const run=join(swim,'train-cp2');
const training=readFileSync(join(run,'run/progress.csv'),'utf8').trim().split(/\r?\n/).map(s=>s.split(','));
const logged=Array.from(readFileSync(join(run,'log.txt'),'utf8').matchAll(/ update (\d+) wall /g),m=>Number(m[1]));
const selected=training.filter(r=>+r[0]>=3131 && +r[0]<=3320);
assert.equal(selected.length,190);
const substeps=selected.reduce((sum,r,i)=>{
  assert.equal(+r[0],3131+i);
  assert.equal(logged[i],+r[0]);
  assert(Number.isSafeInteger(+r[12]) && +r[12]>0);
  return sum+Number(r[12]);
},0);
const actor=readFileSync(join(run,'run/actors/actor-3320.bin'));
assert.deepEqual(actor,readFileSync('tools/pond-whole-pond/godot-preview/live_data/preview-chooser-crossing-cp2-3320.bin'));
// The chooser header follows the 24-byte checkpoint header.
assert.deepEqual([24,28,32,36,40,44].map(offset=>actor.readUInt32LE(offset)),[0x444e5057,5,92,64,14,40]);
assert.match(readFileSync('tools/pond-whole-pond/train.cu','utf8'),/constexpr int worlds = 1024, decisions = 16/);
assert.match(readFileSync('src/rl/flexible_tail_motor.h','utf8'),/constexpr float motor_control_s = \.02f/);
assert(html.includes('Every 0.8 seconds') && html.includes('uses 92 inputs') && html.includes('1,024 simulated ponds'));
assert(html.includes('<strong>'+(substeps/1e9).toFixed(2)+' billion</strong>'));
assert(html.includes(substeps.toLocaleString('en-US')+' physics steps'));
const region = /<!-- practice-results -->[\s\S]*?<!-- results-end -->/;
assert(region.test(html));
const updated = html.replace(region, '<!-- practice-results -->\n          '+chart+'\n          <!-- results-end -->');
if (mode === '--write') writeFileSync(path,updated);
else assert.equal(updated, html, 'Evidence differs from the published chart');
console.log({substeps, bins, cp2, m18});

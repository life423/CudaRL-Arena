import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import {execFileSync} from 'node:child_process';
import {repo,hash,gait,motor} from './shore-boundary-run.mjs';
import {csv} from './publication.mjs';

const evidence = path.join(repo,'assets/research-evidence');
const data = path.join(evidence,'pond-flexible-tail-sequence-ppo-v1/data');
const dir = path.join(data,'held-out');
const exe = path.join(repo,'build/flexible-tail/request-selection-v1/native/Release/shore_free_choices.exe');
const fixtures = [72,75,80].flatMap(mm=>['ccw','cw'].map(sign=>path.join(evidence,
    'pond-flexible-tail-shore-practice-v1/release-diagnostic', String(mm), 'parallel_'+sign+'-fork.bin')));
const binding = JSON.parse(fs.readFileSync(path.join(evidence,'pond-flexible-tail-request-selection-v1/data/held-out/bindings.json')));
for (const b of binding) assert.equal(hash(path.join(repo,b.file)), b.sha256);
const step = Number(process.argv[2]);
assert(Number.isInteger(step) && step>=0 && step<=4);
const actor = path.join(data,'training','actor-'+step+'.bin');
const score = JSON.parse(fs.readFileSync(path.join(data,'step-'+step+'.json')));
assert.equal(score.fixed.actor,hash(actor));
fs.mkdirSync(dir,{recursive:true});
const file = path.join(dir,'step-'+step+'.csv');
const args = [gait,motor,actor,file,...fixtures];
const begin = performance.now();
execFileSync(exe,args,{timeout:20000,windowsHide:true,cwd:repo});
const cases = csv(file);
assert.equal(cases.length,102);
assert.equal(new Set(cases.map(c=>c.state+'/'+c.replicate)).size,102);
function tally(rows) {
    const sum=key=>rows.reduce((n,c)=>n+Number(c[key]),0);
    return {trials:rows.length, completed:rows.filter(c=>c.fault==='0'&&c.decisions==='20').length,
        sustained:rows.filter(c=>c.fault==='0'&&Number(c.longest_moving_near_s)>=15).length,
        mean_initial_straight_probability:sum('p_straight')/rows.length, straight:sum('straight'),
        continued_with_room:sum('continued_with_room'),straightened_with_room:sum('straightened_with_room'),
        reversed_with_room:sum('reversed_with_room'), longest_s:Math.max(...rows.map(c=>Number(c.longest_moving_near_s)))};
}
const result={step,actor:hash(actor),evaluator:hash(exe),elapsed_s:(performance.now()-begin)/1000,
    greedy:tally(cases.filter(c=>c.replicate==='-1')),sampled_temperature_1:tally(cases.filter(c=>c.replicate!=='-1'))};
fs.writeFileSync(path.join(dir,'step-'+step+'.json'),JSON.stringify(result,null,2)+'\n',{flag:'wx'});
console.log(result);

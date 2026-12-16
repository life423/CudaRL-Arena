// Read-only development comparisons. Run with node tools/pond-flexible-tail-qualification/paired-frozen.mjs.
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {csv, stallPass} from './publication.mjs';
import {repo, hash} from './shore-boundary-run.mjs';

const evidence = path.join(repo, 'assets/research-evidence');
const sequence = path.join(evidence, 'pond-flexible-tail-sequence-ppo-v1/data');
const cool = path.join(evidence, 'pond-flexible-tail-temperature-v1/data/0.5');
const json = file => JSON.parse(readFileSync(file, 'utf8'));
const groups = ['fixed_bank','fixed_interior','fixed_tangent','sampled_bank','sampled_interior'];
const modes = [
    ['approach', '--maneuver-screen', 0x6d4e126b],
    ['tangent', '--tangent-development', 0x6c11261b],
    ['sampled', '--sampled-cool', 0x74bd1121],
    ['sampled', '--sampled-cool', 0x74bd1122]
];

function outcome(r, horizon) {
    const number = key => {
        assert(r[key]?.trim() && Number.isFinite(+r[key]), 'Invalid '+key);
        return +r[key];
    };
    assert(['0','2'].includes(r.fault) && ['0','1'].includes(r.pass));
    const stopped = r.fault === '2';
    const seconds = number('simulated_s'), accepted = number('accepted_substeps');
    assert(Number.isSafeInteger(accepted) && accepted >= 0 && accepted/800 === seconds);
    assert.equal(number('attempted_substeps'), accepted + Number(stopped));
    assert(stopped ? seconds < horizon && r.pass === '0' : seconds === horizon);
    const close_s = number('close_s'), moving_s = number('longest_moving_near_s');
    assert(0 <= moving_s && moving_s <= close_s && close_s <= seconds);
    const clearance = number('min_clearance_mm'), stallsOK = stallPass(r);
    return {safe: !stopped && r.pass === '1' && clearance > 0 && stallsOK, stopped, seconds,
        close_s, moving_s, stall_controls: +r.max_stall_controls, cells: number('unique_cells')};
}

export function readCheckpoint(data, step) {
    const name = 'step-'+step, score = json(path.join(data, name+'.json'));
    const actor = hash(path.join(data, 'training', 'actor-'+step+'.bin'));
    assert.equal(score.step, step);
    assert.equal(score.fixed.actor, actor);
    assert.deepEqual(score.fixed, json(path.join(data, 'screen', name, 'score.json')));
    const runs = [], cases = new Map(), sampledStarts = [];
    for (const [suite, mode, seed] of modes) for (const depth of [72,75,80]) {
        const sampled = suite === 'sampled', tangent = suite === 'tangent';
        const dir = path.join(data, sampled ? 'sampled' : 'screen', name, sampled ? String(seed) : suite, String(depth));
        const {inputs,args,code,timeout,signal} = json(dir+'.receipt.json');
        assert.deepEqual([code,timeout,signal], [0,false,null], dir);
        assert.deepEqual(args.slice(5), ['0',mode,String(seed)], dir);
        assert.equal(inputs.length,5);
        for (const i of inputs) assert.match(i.hash,/^[0-9A-F]{64}$/);
        const [exe,gait,motor,policy,fixture] = inputs.map(i=>i.hash);
        assert.equal(policy,actor,dir);
        const starts = hash(path.join(dir,'starts.csv'));
        if (sampled) sampledStarts.push(starts);
        const physical = suite === 'approach' ? hash(path.join(dir,'initial-physical-states.bin')) : null;
        runs.push({mode,seed,depth,exe,gait,motor,fixture,starts,physical});
        const ids = rows => {
            for (const r of rows) assert.deepEqual([r.seed,r.depth_mm],[String(seed),String(depth)],dir);
            return rows.map(r=>r.case).sort();
        };
        const rows = csv(path.join(dir,'cases.csv'));
        assert.equal(rows.length, tangent ? 4 : 8, dir);
        assert.deepEqual(ids(rows),ids(csv(path.join(dir,'starts.csv'))),dir);
        for (const r of rows) {
            assert.equal(r.suite,tangent ? 'tangent' : r.case.split('_')[0],dir);
            const group = (sampled ? 'sampled_' : 'fixed_') +
                (tangent || r.suite === 'interior' ? r.suite : 'bank');
            // The native sampled RNG uses placement seed, depth, case name and decision number.
            const key = [group,seed,depth,r.case].join('/');
            assert(!cases.has(key),'Duplicate '+key);
            cases.set(key,outcome(r,tangent ? 40 : 120));
        }
    }
    if (score.temp !== undefined) assert.deepEqual(sampledStarts,score.starts);
    const count = group => [...cases].filter(([key,r])=>key.startsWith(group+'/') && r.safe).length;
    assert.deepEqual(groups.map(count),[score.fixed.approach,score.fixed.interior,score.fixed.tangent,
        score.sampled_bank,score.sampled_interior]);
    return {actor,score,cases,runs};
}

// Changes in stall length or exposure are interpretable only over the same full horizon.
function describe(pairs) {
    const complete = pairs.filter(([,a,b])=>!a.stopped && !b.stopped);
    const metric = key => {
        const values = [1,2].map(i=>complete.map(p=>p[i][key]));
        return {mean:values.map(v=>v.length ? +(v.reduce((a,b)=>a+b,0)/v.length).toFixed(4) : null),
            max:values.map(v=>v.length ? Math.max(...v) : null),
            increased:complete.filter(([,a,b])=>b[key]>a[key]).length,
            decreased:complete.filter(([,a,b])=>b[key]<a[key]).length};
    };
    const flips = win => pairs.filter(([,a,b])=>a.safe!==b.safe && b.safe===win)
        .map(([key,before,after])=>({key,before,after}));
    return {pairs:pairs.length, safe:[1,2].map(i=>pairs.filter(p=>p[i].safe).length),
        wins:flips(true), losses:flips(false), full_pairs:complete.length,
        close_s:metric('close_s'), longest_moving_near_s:metric('moving_s'),
        max_stall_controls:metric('stall_controls'), unique_cells:metric('cells')};
}

export function compareFrozen(parent, candidate) {
    assert.deepEqual(candidate.runs,parent.runs,'Mismatched starts, seeds or evaluation inputs');
    assert.deepEqual([...candidate.cases.keys()].sort(),[...parent.cases.keys()].sort(),'Mismatched cases');
    const pairs = [...parent.cases].map(([key,a])=>[key,a,candidate.cases.get(key)]);
    return Object.fromEntries(groups.map(group=>[group,describe(pairs.filter(([key])=>key.startsWith(group+'/')))]));
}

export function sequenceReport() {
    const parent = readCheckpoint(cool,0);
    assert.equal(parent.score.temp,0.5);
    const {scores,selected,files} = json(path.join(sequence,'result.json'));
    const actors = files.filter(f=>/^actor-\d+\.bin$/.test(f.file));
    assert(scores.length > 0 && scores.length === actors.length);
    const comparisons = [], gates = [];
    for (const [step,score] of scores.entries()) {
        const candidate = readCheckpoint(sequence,step);
        assert.equal(candidate.actor,actors.find(f=>f.file==='actor-'+step+'.bin')?.sha256);
        assert.deepEqual(score,candidate.score);
        const paired = compareFrozen(parent,candidate);
        if (!step) {
            assert.equal(candidate.actor,parent.actor);
            assert.deepEqual(candidate.cases,parent.cases,'Step zero must reproduce the frozen parent');
        } else comparisons.push({step,paired});
        const {fixed,retained,eligible} = score;
        gates.push({step,retained,eligible,sustained:fixed.sustained,depthSigns:fixed.depthSigns});
    }
    return {order:['temperature-0.5 step 0','sequence checkpoint'],comparisons,recorded_gates:gates,selected};
}

if (process.argv[1] && path.resolve(process.argv[1])===fileURLToPath(import.meta.url))
    console.log(JSON.stringify(sequenceReport(),null,2));

// Offline ranking and distribution checks on the frozen one-step chooser's training states.
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {readFileSync} from 'node:fs';

const root = new URL('../../', import.meta.url);
const trace = 'build/flexible-tail/collector-speed-v1/baseline/trace.bin';
const archive = 'assets/research-evidence/pond-flexible-tail-collector-profile-v1/runs.json';
const rows = 24 * 1024, turns = 5, speeds = 3, actions = turns * speeds;

function readTrace() {
    const receipt = JSON.parse(readFileSync(new URL(archive, root), 'utf8'));
    const baseline = receipt.runs.find(r => r.n === 'baseline');
    assert.equal(receipt.temperature, '0.5');
    const bytes = readFileSync(new URL(trace, root));
    const sha256 = createHash('sha256').update(bytes).digest('hex').toUpperCase();
    assert.equal(sha256, baseline.files.find(f => f.file === 'trace.bin').sha256, trace);
    assert.equal(bytes.toString('ascii', 0, 8), 'CDRLCKP1');
    assert.equal(bytes.readBigUInt64LE(8), BigInt(bytes.length - 24));

    // request-early-checkpoints.cu writes length-prefixed 32-bit arrays after the header.
    let offset = 24;
    function field(n) {
        assert.equal(bytes.readBigUInt64LE(offset), BigInt(n));
        offset += 8 + 4 * n;
        return bytes.subarray(offset - 4 * n, offset);
    }
    field(rows * 65); // skip observations
    return {sha256, logits: field(rows * actions), draws: field(rows), oldLogP: field(rows)};
}

const indices = n => Array.from({length:n}, (_, i) => i);
const sum = xs => xs.reduce((a,b) => a+b, 0);
const mean = xs => sum(xs) / xs.length;
const max = xs => Math.max(...xs);
const argmax = xs => xs.indexOf(max(xs));
function logSumExp(xs) {
    const peak = max(xs);
    return peak + Math.log(sum(xs.map(x => Math.exp(x - peak))));
}
function logSoftmax(xs) {
    const z = logSumExp(xs);
    return xs.map(x => x - z);
}
const entropy = lp => -sum(lp.map(x => Math.exp(x) * x));

// Action = 5 * speed + turn. Center each head before its own softmax.
function split(logits, pool) {
    function head(groups) {
        const scores = groups.map(pool);
        const center = mean(scores);
        return logSoftmax(scores.map(x => x - center));
    }
    const turn = head(indices(turns).map(t => indices(speeds).map(s => logits[s * turns + t])));
    const speed = head(indices(speeds).map(s => logits.slice(s * turns, s * turns + turns)));
    return speed.flatMap(s => turn.map(t => s + t));
}

const {sha256, logits, draws, oldLogP} = readTrace();
const pools = {mean, marginal:logSumExp, max};
const projections = Object.fromEntries(Object.keys(pools).map(name => [name, {
    greedy_agree:0, turn_agree:0, speed_agree:0, mean_kl_nats:0, mean_entropy_nats:0,
    sampled_ratios_outside_0_8_to_1_2:0
}]));
let maxError = 0, parentEntropy = 0;
for (let i = 0; i < rows; ++i) {
    // The saved behavior logits already include the inverse temperature.
    const scores = indices(actions).map(j => logits.readFloatLE(4 * (i * actions + j)));
    assert(scores.every(Number.isFinite));
    const lp = logSoftmax(scores), best = argmax(scores), draw = draws.readInt32LE(i * 4);
    assert(draw >= 0 && draw < actions);
    const error = Math.abs(lp[draw] - oldLogP.readFloatLE(i * 4));
    assert(error <= 1e-5, 'Behavior log probability mismatch at row ' + i);
    maxError = Math.max(maxError, error);
    parentEntropy += entropy(lp);
    for (const [name,pool] of Object.entries(pools)) {
        const q = split(scores, pool), top = argmax(q), stats = projections[name];
        assert(Math.abs(logSumExp(q)) < 1e-12);
        stats.greedy_agree += top === best;
        stats.turn_agree += top % turns === best % turns;
        stats.speed_agree += Math.floor(top / turns) === Math.floor(best / turns);
        stats.mean_kl_nats += sum(lp.map((x,j) => Math.exp(x) * (x - q[j])));
        stats.mean_entropy_nats += entropy(q);
        const ratio = Math.exp(q[draw] - lp[draw]);
        stats.sampled_ratios_outside_0_8_to_1_2 += ratio < .8 || ratio > 1.2;
    }
}
for (const stats of Object.values(projections)) {
    stats.mean_kl_nats /= rows;
    stats.mean_entropy_nats /= rows;
}
// The product of the parent marginals minimizes forward KL among independent distributions.
for (const stats of Object.values(projections)) {
    assert(projections.marginal.mean_kl_nats <= stats.mean_kl_nats + 1e-12);
}
console.log(JSON.stringify({
    scope:'Saved training states only. No rollouts, optimizer steps or held-out inputs.',
    trace, sha256, rows, temperature:0.5, max_abs_old_logp_error:maxError,
    kl_direction:'parent to independent product', parent_mean_entropy_nats:parentEntropy / rows,
    projections
}, null, 2));

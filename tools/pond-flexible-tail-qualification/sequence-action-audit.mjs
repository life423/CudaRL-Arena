// Offline only. Use the two unmodified greedy replays, never the intervention.
import assert from 'node:assert/strict';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { csv } from './publication.mjs';

const data = fileURLToPath(new URL('../../assets/research-evidence/pond-flexible-tail-sequence-ppo-v1/data/', import.meta.url));
const speeds = [6, 8, 12];
const rates = [-8, -4, 0, 4, 8];
const speed = action => speeds[Math.floor(action / 5)];
const rate = action => rates[action % 5];
const count = (rows, test) => rows.filter(test).length;

// Compare rankings on the archived state, at T=1. After the first difference
// these remain input comparisons only. A changed choice would change the path.
export function decodeScores(logits) {
    assert.equal(logits.length, rates.length * speeds.length);
    assert(logits.every(Number.isFinite));
    const argmax = values => values.indexOf(Math.max(...values));
    const top = Math.max(...logits);
    const mass = logits.map(x => Math.exp(x-top));
    const turnMass = rates.map((_,i) => mass[i]+mass[i+5]+mass[i+10]);
    const speedMass = speeds.map((_,i) => mass.slice(i*5,(i+1)*5).reduce((a,b)=>a+b,0));
    const turn = argmax(turnMass);
    return {
        conditional: turn + 5 * argmax(speeds.map((_,i)=>logits[turn+5*i])),
        independent: turn + 5 * argmax(speedMass)
    };
}
function number(row, key) {
    assert(row[key]?.trim() && Number.isFinite(+row[key]), 'Missing or invalid ' + key);
    return +row[key];
}
function near(row) {
    const clearance = number(row, 'clearance_bound_mm');
    return clearance > 0 && clearance <= 20;
}

function trace(directory, summary) {
    const rows = csv(path.join(directory, 'traces', summary.case + '.csv'));
    const decisions = [];
    let moving = 0, longest = 0, close = 0, control = 0;
    for (const row of rows) {
        if (row.event === 'decision') {
            assert.equal(number(row, 'control'), control);
            assert.equal(control, 40 * (decisions.length + 1));
            const action = number(row, 'action');
            const logits = Array.from({length: 15}, (_, i) => number(row, 'logit' + i));
            const [best, second] = [...logits.keys()].sort((a, b) => logits[b] - logits[a]);
            assert.equal(action, best, 'Expected unmodified greedy trace');
            assert.equal(number(row, 'requested_speed_mm_s'), speed(action));
            assert(Math.abs(number(row, 'requested_course_rate_deg_s') - rate(action)) < 1e-5);
            decisions.push({action, second, ...decodeScores(logits), near: near(row), samples: 0, moving: 0,
                previous: decisions.at(-1)?.action});
        } else if (row.event === 'macro') {
            control += 4;
            assert.equal(number(row, 'control'), control);
            const inBand = near(row);
            const active = inBand && number(row, 'rolling_speed_mm_s') >= 6;
            if (inBand) ++close;
            moving = active ? moving + 1 : 0;
            longest = Math.max(longest, moving);
            // The first ten 80 ms samples precede the first request.
            const current = decisions.at(-1);
            if (current) {
                ++current.samples;
                if (active) ++current.moving;
            }
        }
    }
    assert.equal(number(rows.at(-1), 'fault'), number(summary, 'fault'));
    assert.equal(number(rows.at(-1), 'time_s'), number(summary, 'simulated_s'));
    assert.equal(close * 8, Math.round(100 * number(summary, 'close_s')));
    assert.equal(longest * 8, Math.round(100 * number(summary, 'longest_moving_near_s')));
    return decisions;
}

function summarize(rows) {
    const pairs = rows.filter(d => d.previous !== undefined);
    const same = pairs.filter(d => rate(d.action) === rate(d.previous));
    return {
        requests: rows.length,
        counts_by_rate_then_speed: rates.map(r => speeds.map(s =>
            count(rows, d => rate(d.action) === r && speed(d.action) === s))),
        runner_up_differs_only_in_speed: count(rows, d => rate(d.action) === rate(d.second)),
        turn_first_changed: count(rows, d => d.action !== d.conditional),
        independent_changed: count(rows, d => d.action !== d.independent),
        adjacent: pairs.length,
        unchanged_turn_rate: same.length,
        changed_speed_only: count(same, d => speed(d.action) !== speed(d.previous)),
        complete_requests: count(rows, d => d.samples === 10),
        all_ten_samples_moving_near: count(rows, d => d.moving === 10)
    };
}

export function auditStep(step, root = data) {
    const dir = path.join(root, 'held-out', 'approach-' + step);
    const cases = csv(path.join(dir, 'cases.csv'));
    assert.deepEqual(cases, csv(path.join(root, 'screen', 'step-' + step, 'approach', '75', 'cases.csv')));
    assert.equal(new Set(cases.map(c => c.case)).size, 8);
    const paths = cases.map(c => ({name:c.case, rows:trace(dir,c)}));
    const decisions = paths.flatMap(p=>p.rows);
    const approach = paths.find(p=>p.name==='approach_ccw').rows;
    return {step, all:summarize(decisions), starting_near:summarize(decisions.filter(d=>d.near)),
        ccw_approach:{first_request:approach[0], ...summarize(approach)}};
}

// These are earlier training states, separate from the greedy screens above.
// "gap_mm" comes from the pre-action observation in request-replay.cu. It
// cannot establish subsequent alignment or staying inside the band.
export function auditPriorFeedback(root = path.resolve(data, '../../pond-flexible-tail-request-diagnostic-v1')) {
    const replay = csv(path.join(root, 'replay', 'reconstructed.csv'));
    const forks = csv(path.join(root, 'paired-outcomes.csv'));
    assert.equal(replay.length, 24 * 1024);
    assert.equal(forks.length, 18 * 4 * 3);
    const practice = lane => {
        const group = Math.floor(lane / 2) % 8; // train.cu practice_for, MANEUVER_ROOM
        return group < 2 ? 'moving' : group < 4 ? 'tangent' : 'interior';
    };
    const training = {};
    for (const [i, row] of replay.entries()) {
        assert.equal(number(row, 'lane'), i % 1024);
        assert.equal(number(row, 'slot'), Math.floor(i / 1024));
        const group = training[practice(+row.lane)] ??= {requests: 0, starting_near: 0, near_nonterminal: 0};
        ++group.requests;
        const gap = number(row, 'gap_mm');
        if (gap > 0 && gap <= 20) {
            ++group.starting_near;
            if (!number(row, 'done')) ++group.near_nonterminal;
        }
    }
    const sustained = forks.filter(r => number(r, 'sustained') === 1).map(r => ({
        lane: +r.lane, practice: practice(+r.lane), stream: +r.rep,
        first: ['continue', 'straighten', 'reverse'][+r.kind],
        moving_near_s: +r.near, time_limit: +r.training_clock_expired, discounted_tangent: +r.tangent
    }));
    return {training, forks: forks.length, sustained};
}

if (path.resolve(process.argv[1] ?? '') === fileURLToPath(import.meta.url)) {
    console.log(JSON.stringify({
        scope: 'Eight greedy 75 mm development starts per step. No reward inferred from greedy traces.',
        pairs: 'Within a case. Starting near refers to the second decision of each pair.',
        moving_near: '80 ms samples at 0 < clearance <= 20 mm and rolling speed >= 6 mm/s.',
        rates_deg_s: rates, speeds_mm_s: speeds, steps: [auditStep(1), auditStep(2)],
        prior_request_diagnostic_v1: {
            scope: 'Separate archived rollout and stratified forks. Near starts alone do not establish reward eligibility.',
            ...auditPriorFeedback()
        }
    }, null, 2));
}

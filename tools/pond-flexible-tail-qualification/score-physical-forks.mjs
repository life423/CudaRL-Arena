// Audit tables emitted by shore_geometry_audit and join them to independent native forks.
import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';

const evidence = 'assets/research-evidence/pond-flexible-tail-shore-root-cause-v1';
const clearance = evidence + '/clearance';
const build = 'build/flexible-tail/shore-root-cause-v1/geometry-build';
const hash = file => crypto.createHash('sha256').update(fs.readFileSync(file)).digest('hex');
const readRows = file => {
    // These local diagnostic schemas contain plain identifiers, numbers and paths.
    const lines = fs.readFileSync(file, 'utf8').trim().split(/\r?\n/);
    const fields = line => line.split(',').map(x => x.replace(/^"|"$/g, ''));
    const header = fields(lines.shift());
    return lines.map(line => {
        const row = fields(line);
        if (row.length !== header.length) throw Error('CSV schema mismatch ' + file);
        return Object.fromEntries(header.map((name, i) => [name, row[i]]));
    });
};
const sources = {fixed:'forks/fixed-forks-cpu.csv', unseen:'unseen/forks-cpu.csv', stalls:'stalls/forks-cpu.csv'};
const report = {suites:{}, files:[], archived_decisions:[], optimizer_updates:0};
for (const [suite, baseline] of Object.entries(sources)) {
    const tablePath = clearance + '/held-' + suite + '.csv';
    const referencePath = evidence + '/' + baseline;
    const reference = new Map(readRows(referencePath).filter(r => r.plan === 'held').map(r => [r.id+':'+r.action, r]));
    const states = new Set();
    const rows = readRows(tablePath);
    const stats = {decisions:0, trajectories:0, accepted:0, attempted:0, complete:0, censored:0, strictly_positive_physical_lower:0, min_lower_mm:Infinity, negative_forecast_completed_clear:0, positive_forecast_native_stop:0, unavailable_forecast:0, native_timing_or_fault_mismatches:0, max_native_min_diff_mm:0};
    for (const r of rows) {
        const state = r.state.replaceAll('\\','/');
        const rel = state.split('/clearance/states/')[1];
        const id = suite === 'fixed'
              ? rel.replace('/phase','-p').replace(/\.bin$/,'')
              : rel.split('/')[1] + '-' + path.basename(rel).replace(/-a\d+\.bin$/,'');
        const key = id + ':' + r.action;
        const original = reference.get(key);
        if (!original) throw Error('Missing or repeated case '+key);
        reference.delete(key);
        if (!states.has(state)) report.archived_decisions.push({suite,id,state,sha256:hash(state)});
        states.add(state);
        const done = r.censored === '0', pred = Number(r.forecast_mm);
        stats.trajectories++;
        stats.accepted += Number(r.accepted_substeps);
        stats.attempted += Number(r.attempted_substeps);
        stats.complete += Number(done);
        stats.censored += Number(!done);
        const lower = Number(r.observed_physical_min_lower_mm);
        stats.strictly_positive_physical_lower += Number(lower > 0);
        stats.min_lower_mm = Math.min(stats.min_lower_mm,lower);
        stats.negative_forecast_completed_clear += Number(pred <= 0 && done && lower > 0);
        stats.positive_forecast_native_stop += Number(pred > 0 && !done);
        stats.unavailable_forecast += Number(!Number.isFinite(pred));
        stats.native_timing_or_fault_mismatches += Number(['accepted_substeps','attempted_substeps','guard'].some(field => Number(r[field]) !== Number(original[field])));
        stats.max_native_min_diff_mm = Math.max(stats.max_native_min_diff_mm, Math.abs(Number(r.observed_native_min_mm)-Number(original.actual_min_gap_mm)));
    }
    if (reference.size || rows.length !== states.size*15) throw Error('Incomplete suite '+suite);
    stats.decisions = states.size;
    report.suites[suite] = stats;
    report.files.push(...[tablePath,referencePath].map(file => ({file,sha256:hash(file)})));
}
report.total = {};
for (const key of Object.keys(report.suites.fixed)) {
    const values = Object.values(report.suites).map(s => s[key]);
    report.total[key] = key === 'min_lower_mm' ? Math.min(...values)
                      : key === 'max_native_min_diff_mm' ? Math.max(...values) : values.reduce((a,b)=>a+b,0);
}
const clocks = ['held-all-wall.txt','held-stall-wall.txt'].map(file => fs.existsSync(build + '/' + file) ? Number(fs.readFileSync(build + '/' + file,'utf8').trim()) : null);
report.evaluation_wall_seconds = {fixed_and_unseen:clocks[0],stalls:clocks[1]};
report.semantics = 'Full 24-second held requests on unchanged steering and physics, or original guard. Physical bounds apply only to observed substeps. NaN means forecast unavailable.';
fs.writeFileSync(clearance + '/held-comparison.json',JSON.stringify(report,null,2)+'\n');
console.log(JSON.stringify({suites:report.suites,total:report.total},null,2));


import assert from 'node:assert/strict';
import { execFile } from 'node:child_process';
import { promisify } from 'node:util';
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { gait, motor, parent, fixture, repo, hash } from '../pond-flexible-tail-qualification/shore-boundary-run.mjs';
import { csv } from '../pond-flexible-tail-qualification/publication.mjs';

const run = promisify(execFile);
const study = 'build/flexible-tail/shore-root-cause-v1';
const captures = study + '/stalls';
const out = process.argv[2] || study + '/stall-witnesses';
const binary = study + '/diagnostic-build/Release/shore_witness.exe';
const events = JSON.parse(readFileSync(captures + '/crossings.json'));
const matrix = csv(captures + '/forks.csv');
const stateLines = readFileSync(captures + '/states.tsv','utf8').trim().split(/\r?\n/).slice(1);
const states = new Map(stateLines.map(line => {
    const columns = line.split('\t');
    return [columns[0],columns[6]];
}));
mkdirSync(out);
const attempts = [], started = performance.now();
async function replay(event, control, plans, suffix) {
    const dir = out + '/' + event.case_id + '-c' + control + '-' + suffix;
    const data = plans.map(r => [event.case, control, r.hold_decisions, r.action, r.chosen, states.get(r.id)].join('\t'));
    writeFileSync(dir + '.witness.tsv', data.join('\n')+'\n', {flag:'wx'});
    const [, seed, depth] = event.case_id.split('-');
    const args = [gait, motor, parent, fixture(+depth), dir, '0', '--seeded-bank', seed];
    await run(binary, args, {cwd:repo,timeout:120000,windowsHide:true});
    for (const artifact of ['cases.csv','starts.csv'])
        assert.equal(hash(dir+'/'+artifact),hash(captures+'/'+event.case_id+'/'+artifact));
    const rows = csv(dir+'/'+event.case+'.witness.csv');
    for (const r of rows) {
        assert.equal(+r.control,control);
        const inherited = Math.max(0,control-Math.round(event.first_slow_s*50)+1);
        assert.equal(+r.inherited_stall_controls,inherited);
        attempts.push({owner_seed_depth:event.case_id,...r});
    }
    return rows;
}
async function examine(event) {
    const options = matrix.filter(r => r.id.startsWith(event.case_id+'-'+event.case+'-') && r.plan==='return');
    const times = [...new Set(options.map(r=>+r.control))].sort((a,b)=>b-a);
    let dominated = 0;
    for (const control of times) {
        const at = options.filter(r=>+r.control===control);
        assert.equal(at.length,45);
        at.sort((a,b)=>+a.hold_decisions-+b.hold_decisions || +a.max_stall_controls-+b.max_stall_controls || +a.action-+b.action);
        let rows = await replay(event,control,at.filter(r=>+r.hold_decisions===1),'short');
        let win = rows.find(r=>+r.pass);
        if (!win) {
            // The longer holds have identical requests through the next decision. A stall
            // already disqualifying the swim in that interval cannot be fixed afterward.
            const early = new Set(rows.filter(r=>+r.first_disqualified_control>0 && +r.first_disqualified_control<=control+40)
                                      .map(r=>r.action));
            const longer = at.filter(r=>+r.hold_decisions>1 && !early.has(r.action));
            dominated += early.size*2;
            if (longer.length) {
                rows = await replay(event,control,longer,'longer');
                win = rows.find(r=>+r.pass);
            }
        }
        if (win) return {...event,latest_tested_control:times[0],latest_recovered_control:control,
            dominated_longer_holds:dominated,winning_action:+win.action,hold_decisions:+win.hold,
            natural_action:+win.original,inherited_controls:+win.inherited_stall_controls,
            maximum_stall_controls:+win.stall_controls,minimum_gap_mm:+win.minimum_gap_mm,unique_cells:+win.unique_cells};
    }
    return {...event,latest_tested_control:times[0],latest_recovered_control:null,dominated_longer_holds:dominated};
}
const results = await Promise.all(events.map(examine));
const columns = Object.keys(attempts[0]);
attempts.sort((a,b)=>a.owner_seed_depth.localeCompare(b.owner_seed_depth) || +b.control-+a.control || +a.hold-+b.hold || +a.action-+b.action);
writeFileSync(out+'/attempts.csv',[columns,...attempts.map(r=>columns.map(k=>r[k]))].map(r=>r.join(',')).join('\n')+'\n');
writeFileSync(out+'/summary.json',JSON.stringify({wall_s:(performance.now()-started)/1000,
    branch_count:attempts.length,attempted_substeps:attempts.reduce((sum,r)=>sum+(+r.attempted_substeps),0),
    binary_sha256:hash(binary),motor_sha256:hash(motor),gait_sha256:hash(gait),chooser_sha256:hash(parent),
    candidate_updates:0,results},null,2)+'\n');

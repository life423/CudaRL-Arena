// Opt-in CPU replay of the 18 archived forks. Keep native rewards and CSVs unchanged.
// Run under Windows with VS 2022 Build Tools and the request-diagnostic-v1 archive.
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { repo, hash, gait, motor } from './shore-boundary-run.mjs';
import { csv } from './publication.mjs';

const study = path.join(repo, 'assets/research-evidence/pond-flexible-tail-request-diagnostic-v1');
const replay = path.join(study, 'replay');
const states = path.join(study, 'states.txt');
const actor = path.join(study, '../pond-flexible-tail-request-selection-v1/data/training/actor-1.bin');
const habitat = path.join(repo, 'flexible-tail-preview/habitat.json');
const chooser = path.join(repo, 'tools/pond-flexible-tail-chooser');
const original = path.join(chooser, 'request-forks.cpp');
const read = f => fs.readFileSync(f, 'utf8');
const receipt = path.join(study, 'forks.receipt.json');
const historical = JSON.parse(read(receipt)).bound;
for (const f of [states, gait, motor, actor, habitat]) {
    assert.equal(hash(f), historical.find(b => path.resolve(repo, b.file) === f)?.sha256, f);
}
const lanes = read(states).trim().split(/\r?\n/).map(line => Number(line.split(/\s+/)[1]));
assert.equal(new Set(lanes).size, 18);
const archive = lane => path.join(study, 'forks', lane + '.csv');
const sourceFiles = [fileURLToPath(import.meta.url), original, receipt, states, gait, motor, actor, habitat,
    path.join(replay, 'networks.bin'), ...lanes.flatMap(l => [path.join(replay, l + '.bin'), archive(l)])];
const pins = sourceFiles.map(f => ({file: path.relative(repo, f), sha256: hash(f)}));
const parent = path.join(repo, 'build/flexible-tail');
fs.mkdirSync(parent, {recursive: true});
const build = fs.mkdtempSync(path.join(parent, 'contour-shadow-'));
const write = (file, data) => fs.writeFileSync(path.join(build, file), data, {flag:'wx'});
const dest = path.join(build, 'forks');
const exe = path.join(build, 'shadow.exe');
console.log(build);
write('inputs.json', JSON.stringify({pins, timeout_ms:120000}, null, 2));

// Monitor the original entry and every 80 ms motor endpoint. Do not pass the
// shadow flag into advance() or change the historical tangent/visit accounting.
let src = read(original);
function inject(before, after) {
    assert.equal(src.split(before).length, 2, 'Expected a unique insertion point: ' + before);
    src = src.replace(before, after);
}
inject('void branch(std::ostream& out,', 'void branch(std::ostream& out,std::ostream& audit,');
inject('branch(steps,snap,', 'branch(steps,audit,snap,');
inject('steps<<std::setprecision', String.raw`std::ofstream audit(out/(std::to_string(lane)+"-credit.csv"));
            audit.exceptions(std::ios::failbit|std::ios::badbit);
            audit<<std::setprecision(10)<<"lane,rep,kind,step,tangent,shadow,attempted,accepted\n";
            steps<<std::setprecision`);
inject('bool stayed=true;', 'bool in_band=clearance(w)>0&&clearance(w)<=tail::near_shore_m; bool stayed=true;');
inject('const auto entry=w.pose.com_m;', 'const auto attempted=w.attempted_substeps,accepted=w.accepted_substeps; const auto entry=w.pose.com_m;');
inject('native_base+=r.reward;', 'in_band &= clearance(w)>0&&clearance(w)<=tail::near_shore_m; native_base+=r.reward;');
inject('total+=weight*reward;', String.raw`const float credit=in_band&&!w.fault?shore_credit(entry,w.pose.com_m,dt):0;
        audit<<lane<<','<<rep<<','<<kind<<','<<t<<','<<start.tangent<<','<<credit<<','
             <<(w.attempted_substeps-attempted)<<','<<(w.accepted_substeps-accepted)<<'\n';
        total+=weight*reward;`);
write('shadow.cpp', src);
const p = JSON.parse(read(habitat));
const dims = [p.water_radius_x_m, p.water_radius_z_m, p.flat_radius_x_m, p.flat_radius_z_m, p.floor_y_m, p.reference_scale_m];
write('habitat_config.h', '#pragma once\n#include "environment/pond_geometry_v1.h"\n' +
    'inline constexpr cudarl::pond_geometry_v1::Parameters larger_pond{' + dims.join(',') + '};\n');
const definitions = 'SUSTAINED_CHOOSER RATE_CHOOSER RELIABLE_CHOOSER APPENDED_COVERAGE MANEUVER_ROOM SHORE_PRACTICE DUAL_FORECAST LOCAL_WET_CLEARANCE LOCAL_CAPSULE_FOOTPRINT CERTIFY_CAPSULE REQUEST_SELECTION EPISODIC_BANK OPEN_WATER MOVING_STARTS COVERAGE_CHOOSER REGION_CREDIT THREE_DEPTHS DISTANT_COVERAGE';
write('compile.rsp', ['/nologo /O2 /Ob2 /EHsc /MT /fp:precise /std:c++17 /DNDEBUG /DWIN32 /D_WINDOWS',
    ...definitions.split(' ').map(d => '/DCUDARL_' + d + '=1'),
    ...[chooser, path.join(repo, 'src'), path.join(repo, 'src/nn')].map(d => '/I"' + d + '"'),
    '/Feshadow.exe shadow.cpp "' + path.join(repo, 'src/core/checkpoint.cpp') + '"'].join('\n') + '\n');
const options = {cwd:build, windowsHide:true, timeout:120000, encoding:'utf8'};
const vc = path.join(process.env['ProgramFiles(x86)'], 'Microsoft Visual Studio/2022/BuildTools/VC/Auxiliary/Build/vcvars64.bat');
execFileSync('cmd.exe', ['/d', '/s', '/c', 'call "%SHADOW_VC%" >nul && cl @compile.rsp'],
    {...options, stdio:'inherit', windowsVerbatimArguments:true, env:{...process.env, SHADOW_VC:vc}});
const start = performance.now();
const output = execFileSync(exe, [gait, motor, states, replay, actor, dest], options);
const seconds = (performance.now() - start) / 1000;
assert.equal(output, JSON.parse(read(receipt)).stdout);
for (const pin of pins) assert.equal(hash(path.join(repo, pin.file)), pin.sha256, pin.file);
for (const lane of lanes) assert.equal(hash(path.join(dest, lane + '.csv')), hash(archive(lane)), 'Fork mismatch ' + lane);

const summary = {seconds, exe_sha256: hash(exe), matched_files: lanes.length, attempted:0, accepted:0,
    tangent_rows:0, moving_rows:0, positive_moving_rows:0, branches:0, moving:[]};
for (const lane of lanes) {
    const rows = csv(archive(lane));
    const monitor = csv(path.join(dest, lane + '-credit.csv'));
    assert.equal(rows.length, monitor.length);
    const moving = Math.floor(lane / 2) % 8 < 2;
    const branches = new Map();
    for (const [i, m] of monitor.entries()) {
        const r = rows[i];
        for (const k of ['lane','rep','kind','step']) assert.equal(m[k], r[k]);
        assert.equal(+m.tangent, moving ? 0 : 1);
        assert(+m.shadow >= 0 && +m.shadow <= .128001);
        summary.attempted += +m.attempted;
        summary.accepted += +m.accepted;
        if (moving) {
            assert.equal(+r.tangent, 0);
            ++summary.moving_rows;
            if (+m.shadow > 0) ++summary.positive_moving_rows;
        } else {
            assert.equal(m.shadow, r.tangent);
            ++summary.tangent_rows;
        }
        const key = r.rep + '/' + r.kind;
        if (!branches.has(key)) branches.set(key, {lane, stream:+r.rep, first:['continue','straighten','reverse'][+r.kind],
            steps:0, positive:0, discounted_shadow:0});
        const b = branches.get(key);
        assert.equal(+r.step, b.steps++);
        if (+m.shadow > 0) ++b.positive;
        b.discounted_shadow += .994 ** +r.step * +m.shadow;
        b.longest_moving_near_s = +r.max_near_s;
        b.fault = +r.fault;
        b.expired = +r.training_clock_expired;
    }
    assert.equal(branches.size, 12);
    summary.branches += branches.size;
    if (moving) summary.moving.push(...branches.values());
}
write('summary.json', JSON.stringify(summary, null, 2) + '\n');
console.log(JSON.stringify({...summary, moving:summary.moving.filter(r => r.longest_moving_near_s >= 15)}, null, 2));

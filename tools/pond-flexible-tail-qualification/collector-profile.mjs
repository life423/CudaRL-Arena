// Compare two frozen executions of the exact same 24 x 1,024 CUDA workload.
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {csv} from './publication.mjs';
import {hash, repo} from './shore-boundary-run.mjs';

const json = file => JSON.parse(readFileSync(file, 'utf8'));
const archive = path.join(repo, 'assets/research-evidence/pond-flexible-tail-sequence-ppo-v1/data');
const reference = json(path.join(archive, 'result.json'));
const pin = name => reference.files.find(f => f.file === name).sha256;
const stages = ['start_ms','observe_ms','policy_ms','move_ms','timeout_observe_ms',
    'bootstrap_ms','wall_less_gpu_ms','wall_ms'];

function readProfile(dir) {
    const data = csv(path.join(dir,'waves.csv'));
    assert.equal(data.length,24);
    assert.equal(hash(path.join(dir,'post.bin')),pin('post-collection.bin'),'Final state mismatch');
    for (const file of ['pairs.csv','collection.csv']) assert.equal(hash(path.join(dir,file)),pin(file),file);
    let attempted=0, accepted=0;
    for (const [i,r] of data.entries()) {
        assert.equal(+r.wave,i+1);
        assert(Number.isSafeInteger(+r.attempted_total) && Number.isSafeInteger(+r.accepted_total));
        assert(+r.accepted_total > accepted && +r.attempted_total-attempted >= +r.accepted_total-accepted);
        attempted=+r.attempted_total;
        accepted=+r.accepted_total;
        for(const key of stages) {
            assert(r[key]?.trim() && Number.isFinite(+r[key]));
            if (key !== 'wall_less_gpu_ms') assert(+r[key]>=0);
        }
    }
    const work=csv(path.join(archive,'training/rollout.csv'))[0];
    assert.equal(attempted,+work.attempted_substeps);
    assert.equal(accepted,+work.accepted_substeps);
    const sum=(rows,key)=>rows.reduce((s,r)=>s+Number(r[key]),0);
    const ms=Object.fromEntries(stages.map(k=>[k,+sum(data,k).toFixed(4)]));
    const times=[0,8,16].map(start=>+(sum(data.slice(start,start+8),'wall_ms')/1000).toFixed(4));
    return {ms, eight_wave_seconds:times, decisions_per_wave_second:24576*1000/ms.wall_ms,
        substeps:data.map(r=>[+r.attempted_total,+r.accepted_total]),
        trace_sha256:hash(path.join(dir,'trace.bin')),post_sha256:hash(path.join(dir,'post.bin'))};
}

export function compareProfiles(baseline, candidate) {
    const a=readProfile(baseline), b=readProfile(candidate);
    assert.deepEqual(a.substeps,b.substeps,'Different physical work');
    assert.equal(a.trace_sha256,b.trace_sha256,'Different observations, probabilities, actions, rewards or value inputs');
    const installed=json(path.join(repo,'flexible-tail-preview/live_data/exploration-deployment.json'));
    assert.equal(installed.motor_update,88);
    assert.equal(installed.chooser_update,16);
    assert.equal(installed.files.length,11);
    for(const file of installed.files) assert.equal(hash(path.join(repo,file.path)),file.sha256,file.path);
    return {scope:'24 sampled waves only. Final bootstrap, startup, trace export and optimization excluded.',
        worlds:1024,decisions:24576,optimizer_steps:0,verified_Godot_files:installed.files.length,
        baseline:a,candidate:b,wave_speedup:a.ms.wall_ms/b.ms.wall_ms};
}
if (process.argv[1] && path.resolve(process.argv[1])===fileURLToPath(import.meta.url)) {
    assert.equal(process.argv.length,4,'Expected baseline and candidate directories');
    console.log(JSON.stringify(compareProfiles(process.argv[2],process.argv[3]),null,2));
}

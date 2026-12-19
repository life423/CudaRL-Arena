import {test} from 'node:test';
import assert from 'node:assert/strict';
import {fileURLToPath} from 'node:url';
import {readFileSync} from 'node:fs';
import path from 'node:path';
import {csv} from './publication.mjs';
import {compareFrozen, readCheckpoint, sequenceReport} from './paired-frozen.mjs';

test('saved fixed, sampled and tangent development results remain separate', () => {
    const {comparisons,recorded_gates,selected} = sequenceReport();
    const [first,second] = comparisons.map(c=>c.paired);
    for (const g of Object.values(first)) assert.equal(g.wins.length+g.losses.length,0);
    assert.deepEqual(second.fixed_bank.safe,[17,16]);
    assert.equal(second.fixed_bank.losses[0].key,'fixed_bank/1833833067/75/approach_ccw');
    assert.equal(second.fixed_bank.losses[0].after.seconds,16.935);
    assert.equal(second.fixed_bank.full_pairs,17);
    assert.deepEqual(second.sampled_bank.safe,[35,36]);
    const gain = second.sampled_bank.wins[0];
    assert.equal(gain.key,'sampled_bank/1958547745/80/inward_ccw');
    assert.deepEqual([gain.before.stall_controls,gain.after.stall_controls],[411,348]);
    assert.deepEqual([gain.before.close_s,gain.after.close_s],[0,0]);
    assert.deepEqual(second.fixed_tangent.longest_moving_near_s.max,[12,12]);
    assert.deepEqual(recorded_gates.map(s=>s.retained),[true,true,false]);
    assert(recorded_gates.every(s=>!s.eligible && s.sustained===0));
    assert.equal(selected,null);
});

test('match keys independent of case order, reject changed seed, starts, inputs or missing case', () => {
    const data = fileURLToPath(new URL('../../assets/research-evidence/pond-flexible-tail-sequence-ppo-v1/data/',import.meta.url));
    const parent = readCheckpoint(data,0);
    const candidate = {...parent,cases:new Map([...parent.cases].reverse())};
    assert.deepEqual(compareFrozen(parent,candidate),compareFrozen(parent,parent));
    for (const field of ['seed','starts','physical','exe','motor','fixture']) {
        const runs = structuredClone(parent.runs);
        runs[0][field] = 'changed';
        assert.throws(()=>compareFrozen(parent,{...candidate,runs}),/Mismatched starts/);
    }
    candidate.cases.delete(candidate.cases.keys().next().value);
    assert.throws(()=>compareFrozen(parent,candidate),/Mismatched cases/);
});

test('moving credit reached every depth but did not change any recorded development outcome',()=>{
    const root = fileURLToPath(new URL('../../assets/research-evidence/',import.meta.url));
    const prior = path.join(root,'pond-flexible-tail-sequence-ppo-v1/data');
    const pilot = path.join(root,'pond-flexible-tail-approach-credit-v1/data');
    const rows = csv(path.join(pilot,'training/exposure.csv'));
    const moving = rows.filter(r=>r.group==='moving');
    assert.deepEqual(moving.map(r=>[+r.depth_index,+r.credited]),[[0,108],[1,59],[2,94]]);
    assert.equal(rows.reduce((total,r)=>total+Number(r.decisions),0),24576);
    assert(rows.filter(r=>r.group==='interior').every(r=>+r.credited===0));
    for(const step of [0,1,2]){
        const a=readCheckpoint(prior,step), b=readCheckpoint(pilot,step);
        assert.equal(a.actor===b.actor,step===0);
        assert.deepEqual(a.cases,b.cases);
        assert.equal(b.score.retained,step<2);
        assert.equal(b.score.eligible,false);
        compareFrozen(a,b);
        for(const {mode,seed,depth} of b.runs){
            const suffix=mode==='--sampled-cool'?['sampled','step-'+step,String(seed)]:
                ['screen','step-'+step,mode==='--maneuver-screen'?'approach':'tangent'];
            const file=path.join(...suffix,String(depth),'cases.csv');
            assert(readFileSync(path.join(prior,file)).equals(readFileSync(path.join(pilot,file))),file);
        }
    }
});

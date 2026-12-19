import assert from 'node:assert/strict';
import {test} from 'node:test';
import fs from 'node:fs';
import path from 'node:path';
import {hash,repo} from './shore-boundary-run.mjs';
import {csv,stallPass} from './publication.mjs';
import {decompose} from './parent-momentum-audit.mjs';

test('removing parent carry keeps the first new gradient in pass two',()=>{
    const f=Math.fround;
    const states=[0,1,2].map(i=>({ages:Array(3).fill(i+1),m:[[4,4],[3,3],[1.5,1.5]][i],
        w:[0,0],v:[1,1],b1:.5,b2:0,lr:1,eps:0}));
    states[1].w.fill(-4);
    states[2].w.fill(f(-4-f(1.5/.875)));
    const {variants}=decompose(states)[1];
    assert.equal(variants.lastWithoutParent[0],f(-4-f(.5/.875)));
    assert.equal(variants.lastWithoutAll[0],-4);
});

for(const name of ['sequence-ppo','approach-credit']){
    test(name+' reproduces both saved actors and matches every 75 mm start',()=>{
        const dir=path.join(repo,'assets/research-evidence/pond-flexible-tail-parent-momentum-v1',name);
        const read=file=>JSON.parse(fs.readFileSync(path.join(dir,file+'.json')));
        const arithmetic=read('arithmetic'),results=read('replay75');
        const start=hash(path.join(dir,'parent/approach75/initial-physical-states.bin'));
        for(const step of [1,2]){
            assert.equal(arithmetic.calculations[step-1].maxError,0);
            assert.equal(arithmetic.actors['actual'+step],arithmetic.actors['full'+step]);
            const counts=read('observations-'+step);
            assert.equal(counts.rows,24576);
            assert.equal(counts.parent_cpu_gpu_greedy_disagreements,0);
            for(const group of [counts.only,counts.without])
                assert.equal(group.reproduced+group.prevented+group.redirected,counts.actual.flips);
        }
        for(const [label,summary] of Object.entries(results)){
            const run=path.join(dir,label,'approach75');
            const receipt=read(label+'/approach75.receipt');
            assert.equal(receipt.inputs[3].hash,arithmetic.actors[label]);
            assert.equal(receipt.code,0);
            assert.equal(receipt.timeout,false);
            assert.equal(hash(path.join(run,'initial-physical-states.bin')),start);
            const row=csv(path.join(run,'cases.csv')).find(r=>r.case==='approach_ccw');
            const decision=csv(path.join(run,'traces/approach_ccw.csv')).find(r=>r.event==='decision');
            assert.equal(+decision.time_s,.8);
            assert.equal(+decision.logit9-Number(decision.logit4),summary.margin);
            assert.equal(+row.simulated_s,summary.seconds);
            assert.equal(row.pass==='1'&&row.fault==='0'&&+row.min_clearance_mm>0&&stallPass(row),summary.safe);
        }
        assert.equal(results.actual2.seconds,16.935);
        assert.equal(results.only2.speed,6);
        assert(!results.only2.safe);
        assert(results.without2.safe&&results.lastWithoutParent2.safe);
        assert.equal(results.without2.speed,8);
    });
}

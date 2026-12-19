import {test} from 'node:test';
import assert from 'node:assert/strict';
import {decodeScores,auditStep,auditPriorFeedback} from './sequence-action-audit.mjs';

test('conditional speed uses the chosen turn column',()=>{
    const logits=Array(15).fill(-100);
    logits[0]=Math.log(8);
    logits[1]=Math.log(3);
    logits[6]=Math.log(4);
    logits[11]=Math.log(2);
    assert.deepEqual(decodeScores(logits),{conditional:6,independent:1});
    assert.throws(()=>decodeScores(logits.slice(1)));
});
test('recorded 75 mm decision and the older forks are separate samples',()=>{
    const step=auditStep(2);
    assert.equal(step.ccw_approach.requests,21);
    assert.equal(step.ccw_approach.first_request.action,4);
    assert.equal(step.ccw_approach.turn_first_changed,0);
    const earlier=auditPriorFeedback();
    assert.equal(earlier.forks,216);
    assert.equal(earlier.sustained.length,3);
    assert(earlier.sustained.every(r=>r.lane===306 && r.stream===3 && r.discounted_tangent===0));
});

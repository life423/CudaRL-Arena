import assert from 'node:assert/strict';
import {test} from 'node:test';
import {validateLane} from './long-memory-review.mjs';

const continued={
    before_generation:3,after_generation:3,before_ended:0,after_ended:0,
    before_decisions:144,after_decisions:168,before_visits:35,after_visits:38,
    terminals:0,ahead80:2,ahead240:4,ahead_either:5
};
test('retains clock and credited cells across two continuing rollouts',()=>{
    validateLane(continued);
    validateLane({...continued,before_decisions:168,after_decisions:192,before_visits:38},continued);
    assert.throws(()=>validateLane({...continued,after_decisions:24}),/decision history/);
    assert.throws(()=>validateLane({...continued,after_visits:34}),/credited water/);
    assert.throws(()=>validateLane({...continued,after_generation:4}),/episode reset/);
    assert.throws(()=>validateLane(continued,continued),/boundary/);
});
test('only a previous ending or a scored terminal permits a fresh swimmer',()=>{
    const end={...continued,terminals:1,after_ended:1};
    validateLane(end);
    validateLane({...continued,before_decisions:168,before_ended:1,before_visits:38,
        after_decisions:24,after_visits:5,after_generation:4},end);
    validateLane({...continued,terminals:2,after_generation:5,after_decisions:4,after_visits:0});
    assert.throws(()=>validateLane({...end,terminals:0}));
    assert.throws(()=>validateLane({...continued,terminals:1,after_generation:4,after_decisions:168}));
});
test('overlapping novelty observations must be counted once per decision',()=>{
    validateLane({...continued,ahead_either:4});
    assert.throws(()=>validateLane({...continued,ahead_either:7}));
    assert.throws(()=>validateLane({...continued,ahead_either:3}));
});

import test from 'node:test';
import assert from 'node:assert/strict';
import {estimate} from './overlap-review.mjs';

const sample=(reward,done=0)=>({reward,value:0,next_value:0,done});
test('overlapping windows retain lane identity, including the final training row',()=>{
    const trace=[];
    for(let t=0;t<47;t++)trace.push(sample(0),sample(t+1));
    const scale=.994*.98;
    for(let t=0;t<24;t++){
        const prefix=estimate(trace,t*2+1,2,24-t),extended=estimate(trace,t*2+1,2,24);
        assert.equal(estimate(trace,t*2,2,24).result,0);
        assert.equal(extended.used,24);
        assert.equal(prefix.used,24-t);
        if(t===0)assert.deepEqual(prefix,extended);
        if(t===23)assert.equal(prefix.result,24);
        const expected=Array.from({length:24},(_,i)=>(t+i+1)*scale**i).reduce((a,b)=>a+b,0);
        assert(Math.abs(extended.result-expected)<1e-9);
    }
});
test('no post-terminal reward enters credit on either side of a continuation seam',()=>{
    for(const stop of [23,24]){
        const trace=Array.from({length:47},(_,t)=>sample(t>stop?1000:t===stop?-5:0,Number(t===stop)));
        const score=estimate(trace,23,1,24);
        assert.equal(score.used,stop-22);
        assert.equal(score.result,-5*(.994*.98)**(stop-23));
        trace[stop].next_value=2;
        assert.throws(()=>estimate(trace,23,1,24));
    }
});
test('a continuing endpoint uses the next critic value, without sampling another action',()=>{
    assert.equal(estimate([{reward:1,done:0,value:4,next_value:8}],0,1,1).result,1+.994*8-4);
});

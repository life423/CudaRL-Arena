import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import path from 'node:path';
import {test} from 'node:test';
import {hash,repo} from './shore-boundary-run.mjs';
import {csv} from './publication.mjs';
import {compareFrozen,readCheckpoint} from './paired-frozen.mjs';

const evidence=path.join(repo,'assets/research-evidence');
const base=path.join(evidence,'pond-flexible-tail-sequence-ppo-v1/data/training');
const root=path.join(evidence,'pond-flexible-tail-split-chooser-v1');
const read=(...parts)=>JSON.parse(readFileSync(path.join(root,...parts),'utf8'));
const cp=(arm,step)=>readCheckpoint(path.join(root,arm),step);

test('both CUDA runs preserved the parent and learned only the new actor outputs',()=>{
    const parent=readFileSync(path.join(base,'actor-0.bin'));
    assert.equal(parent.readBigUInt64LE(64),2607n);
    for(const arm of ['joint','split']){
        const dir=path.join(root,arm,'training');
        const result=read(arm,'result.json'), split=arm==='split';
        const roll=read(arm,'collection.json');
        assert.deepEqual([+roll.worlds,+roll.decisions],[1024,24576]);
        assert.equal(result.history.length,split?4:1);
        for(const {file,sha256} of result.files)assert.equal(hash(path.join(dir,file)),sha256);
        for(const [step,score] of result.scores.entries()){
            const actor=readFileSync(path.join(dir,'actor-'+step+'.bin'));
            assert.equal(actor.readUInt32LE(24),0x31504853);
            assert.equal(actor.readUInt32LE(28),1);
            assert.equal(actor.readUInt32LE(32),Number(split));
            assert.deepEqual(actor.subarray(44,68+2607*4),parent.subarray(48));
            const offset=68+2607*4;
            assert.equal(actor.readBigUInt64LE(offset),split?264n:495n);
            const learned=actor.subarray(offset+8);
            assert.equal(learned.length,(split?264:495)*4);
            assert.equal(learned.some(x=>x!==0),step>0);
            assert.deepEqual(score,cp(arm,step).score);
            if(step){
                const h=result.history[step-1];
                assert.equal(+h.actor_adam_steps,step);
                assert(+h.speed_or_joint_l2>0 && +h.exact_kl<=.05);
                assert.equal(+h.turn_l2>0,split);
            }
        }
    }
    for(const file of ['collection.csv','pairs.csv','post-collection.bin'])
        assert.equal(hash(path.join(root,'joint/training',file)),hash(path.join(base,file)));
});

test('matched screens distinguish clean finishes from sustained shoreline swimming',()=>{
    const {comparisons}=read('comparison.json');
    assert.equal(comparisons.length,2);
    for(const [i,c] of comparisons.entries())
        assert.deepEqual(c,{step:i,paired:compareFrozen(cp('joint',i),cp('split',i))});
    for(const group of ['fixed_bank','fixed_interior','fixed_tangent']){
        const initial=comparisons[0].paired[group];
        assert.equal(initial.wins.length+initial.losses.length,0);
    }
    assert.deepEqual(comparisons[1].paired.fixed_bank.safe,[16,17]);
    assert.deepEqual(comparisons[1].paired.sampled_bank.safe,[34,36]);
    for(const step of [2,3]){
        const check=cp('split',step);
        assert.equal(check.cases.size,84);
        assert([...check.cases.values()].every(c=>c.safe));
        const tangent=[...check.cases].filter(([key])=>key.startsWith('fixed_tangent/'));
        assert.equal(Math.max(...tangent.map(([,r])=>r.moving_s)),12);
        assert.equal(check.score.fixed.sustained,0);
        assert(check.score.retained && !check.score.eligible);
    }
    const last=cp('split',4);
    assert.equal(last.score.retained,false);
    const failure=last.cases.get('sampled_interior/1958547746/75/interior_moving');
    assert(failure.stopped && failure.seconds===38.74);
});

test('the 75 mm speed and 80 mm turn decisions first diverge on matched poses',()=>{
    function first(arm,step,depth,name){
        const decisions=(a,i)=>csv(path.join(root,a,'screen','step-'+i,'approach',
            String(depth),'traces',name+'.csv')).filter(r=>r.event==='decision');
        const old=decisions('joint',0),current=decisions(arm,step);
        const i=current.findIndex((r,j)=>r.action!==old[j].action);
        assert(i>=0);
        for(const field of ['time_s','x_m','y_m','z_m','heading_x','heading_z','actual_COM_speed_mm_s'])
            assert.equal(current[i][field],old[i][field]);
        return [+current[i].time_s,+old[i].action,+current[i].action];
    }
    assert.deepEqual(first('joint',1,75,'approach_ccw'),[.8,9,4]);
    assert.deepEqual(first('split',2,75,'approach_ccw'),[6.4,14,9]);
    assert.deepEqual(first('split',2,80,'parallel_cw'),[7.2,11,14]);
    const key='fixed_bank/1833833067/80/parallel_cw';
    assert.deepEqual([0,2].map(i=>cp('split',i).cases.get(key).stall_controls),[410,238]);
});

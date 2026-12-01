import assert from 'node:assert/strict';
import path from 'node:path';
import {readFileSync,writeFileSync} from 'node:fs';
import {repo,hash} from './shore-boundary-run.mjs';
import {csv} from './publication.mjs';

const data=path.join(repo,'assets/research-evidence/pond-flexible-tail-request-selection-v1/data');
const read=file=>JSON.parse(readFileSync(path.join(data,file),'utf8'));
const selection=read('selection.json');
const totals=(rows,key)=>rows.reduce((s,r)=>s+Number(r[key]),0);
const avg=(rows,key)=>rows.length?totals(rows,key)/rows.length:null;
const batches=[];
function actions(rows){
    const counts={continued:0,straightened:0,reversed:0};
    for(const r of rows){
        const rate=Math.sign(Number(r.action)%5-2);
        assert.notEqual(Number(r.turn_before),0);
        if(!rate)++counts.straightened;
        else if(rate===Number(r.turn_before))++counts.continued;
        else ++counts.reversed;
    }
    return {decisions:rows.length,...counts,
        p_straight_before:avg(rows,'p_straight_before'),p_straight_after:avg(rows,'p_straight_after'),
        p_reverse_before:avg(rows,'p_reverse_before'),p_reverse_after:avg(rows,'p_reverse_after')};
}
for(let u=1;u<=selection.last;++u){
    const result=read('update-'+u+'.json');
    const lines=csv(path.join(data,'training','request-decisions-'+u+'.csv'));
    assert.equal(lines.length,24576);
    const depths=[72,75,80].map(mm=>({mm,decisions:lines.filter(r=>+r.depth_mm===mm).length}));
    assert.equal(depths.reduce((s,x)=>s+x.decisions,0),24576);
    const turning=lines.filter(r=>+r.turn_before!==0);
    const room=turning.filter(r=>r.forecast_room==='1'&&+r.gap_mm>0&&+r.gap_mm<=20);
    batches.push({update:u,decisions:lines.length,depths,from_turn:actions(turning),near_with_predicted_room:actions(room),
        actor_steps:result.executed_actor_steps,critic_steps:result.executed_critic_steps,
        process_wall_s:read('update-'+u+'.receipt.json').wall_s});
}
function summarize(rows){
    return {trials:rows.length,safe_finishes:rows.filter(r=>r.fault==='0').length,
        sustained:rows.filter(r=>r.fault==='0'&&+r.longest_moving_near_s>=15).length,
        physical_slots:totals(rows,'decisions'),straight:totals(rows,'straight'),releases:totals(rows,'releases'),
        continued_with_room:totals(rows,'continued_with_room'),straightened_with_room:totals(rows,'straightened_with_room'),
        reversed_with_room:totals(rows,'reversed_with_room'),initial_mean_p_straight:avg(rows,'p_straight'),
        longest_near_s:Math.max(...rows.map(r=>+r.longest_moving_near_s))};
}
const forks={};
for(const arm of ['parent','initial','candidate']){
    const all=csv(path.join(data,'held-out',arm+'.csv'));
    assert.equal(all.length,102);
    forks[arm]={greedy:summarize(all.filter(r=>r.replicate==='-1')),sampled:summarize(all.filter(r=>r.replicate!=='-1'))};
}
for(const f of read('bindings.json'))assert.equal(hash(path.resolve(repo,f.file)),f.sha256);
const result={selection,batches,forks,eligible_for_final_tests:selection.selected!==null};
writeFileSync(path.join(data,'results.json'),JSON.stringify(result,null,2)+'\n',{flag:'wx'});
console.log(JSON.stringify(result));

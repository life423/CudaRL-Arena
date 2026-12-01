import assert from 'node:assert/strict';
import path from 'node:path';
import {writeFileSync} from 'node:fs';
import {evaluate,hash} from './shore-boundary-run.mjs';
import {csv,stallPass} from './publication.mjs';

const safe=r=>r.fault==='0' && r.pass==='1' && +r.min_clearance_mm>0 && stallPass(r);
export async function screenRequests(name,actor,data,credit,evaluator){
    const all=[];
    for(const [suite,mode,seed] of [['tangent','--tangent-development',0x6c11261b],['approach','--maneuver-screen',0x6d4e126b]]){
        const depthRows=await Promise.all([72,75,80].map(async mm=>{
            const out=path.join(data,'screen',name,suite,String(mm));
            await evaluate(actor,mm,out,mode,seed,105,evaluator);
            const ref=path.join(credit,'screen/long',suite,String(mm));
            assert.equal(hash(path.join(out,'starts.csv')),hash(path.join(ref,'starts.csv')));
            if(name==='initial')assert.equal(hash(path.join(out,'cases.csv')),hash(path.join(ref,'cases.csv')));
            return csv(path.join(out,'cases.csv'));
        }));
        all.push(...depthRows.flat());
    }
    const tangent=all.filter(r=>r.suite==='tangent'),interior=all.filter(r=>r.suite==='interior');
    const approach=all.filter(r=>r.suite!=='tangent'&&r.suite!=='interior');
    assert.deepEqual([tangent.length,interior.length,approach.length],[12,6,18]);
    const sustained=tangent.filter(r=>safe(r)&&+r.longest_moving_near_s>=15);
    const depthSigns=[...new Set(sustained.map(r=>r.depth_mm+'_'+r.case.split('_').at(-1)))];
    const score={name,actor:hash(actor),interior:interior.filter(safe).length,approach:approach.filter(safe).length,
        tangent:tangent.filter(safe).length,sustained:sustained.length,depthSigns,
        best_near_s:Math.max(...tangent.map(r=>+r.longest_moving_near_s)),interior_cells:interior.reduce((s,r)=>s+(+r.unique_cells),0),
        failures:all.filter(r=>!safe(r)).map(r=>({suite:r.suite,depth_mm:+r.depth_mm,case:r.case,fault:+r.fault,
            time_s:+r.simulated_s,stall_controls:+r.max_stall_controls,cells:+r.unique_cells}))};
    score.retained=score.interior===6&&score.approach>=17&&score.tangent===12;
    score.eligible=score.retained&&depthSigns.length===6;
    writeFileSync(path.join(data,'screen',name,'score.json'),JSON.stringify(score,null,2)+'\n',{flag:'wx'});
    return score;
}

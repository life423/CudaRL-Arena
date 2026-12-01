import assert from 'node:assert/strict';
import path from 'node:path';
import {mkdirSync,readFileSync,writeFileSync} from 'node:fs';
import {promisify} from 'node:util';
import {execFile} from 'node:child_process';
import {repo,evaluate,hash,parent,gait,motor} from './shore-boundary-run.mjs';
import {csv,stallPass} from './publication.mjs';

const execute=promisify(execFile);
const study=path.join(repo,'build/flexible-tail/credit-window-v1');
const data=path.join(repo,'assets/research-evidence/pond-flexible-tail-credit-window-v1/data');
const prior=path.join(data,'../../pond-flexible-tail-shore-practice-v1/release-diagnostic');
const evaluateWith=path.join(study,'native/Release/pond_flexible_tail_rate_evaluate.exe');
const free=path.join(study,'native/Release/shore_free_choices.exe');
const phases=['parent','initial','short','long','entropy'];
const actor=name=>name==='parent'?parent:name==='initial'?path.join(study,'training/actor-0.bin'):path.join(data,name,'actor.bin');
const save=(f,x)=>writeFileSync(f,JSON.stringify(x,null,2)+'\n',{flag:'wx'});
const read=f=>JSON.parse(readFileSync(f,'utf8'));
const safe=r=>r.fault==='0' && r.pass==='1' && +r.min_clearance_mm>0 && stallPass(r);
const depths=[72,75,80];
const scoreFile=name=>path.join(data,'screen',name,'score.json');
async function screen(name){
    const base=path.dirname(scoreFile(name)),by={};
    for(const [suite,mode,seed] of [['tangent','--tangent-development',0x6c11261b],['approach','--maneuver-screen',0x6d4e126b]]){
        by[suite]=(await Promise.all(depths.map(async mm=>{
            const dir=path.join(base,suite,String(mm));
            await evaluate(actor(name),mm,dir,mode,seed,100,evaluateWith);
            if(name!=='parent')assert.equal(hash(path.join(dir,'starts.csv')),hash(path.join(path.dirname(scoreFile('parent')),suite,String(mm),'starts.csv')));
            return csv(path.join(dir,'cases.csv'));
        }))).flat();
    }
    assert.equal(by.tangent.length,12);
    assert(by.tangent.every(r=>!r.case.startsWith('parallel_')));
    assert.equal(by.approach.length,24);
    const moving=by.tangent.filter(r=>safe(r)&&+r.longest_moving_near_s>=15);
    const interiors=by.approach.filter(r=>r.suite==='interior');
    const score={name,actor_hash:hash(actor(name)),interior:interiors.filter(safe).length,
        interior_cells:interiors.reduce((s,r)=>s+Number(r.unique_cells),0),
        approaches:by.approach.filter(r=>r.suite!=='interior' && safe(r)).length,
        tangent:by.tangent.filter(safe).length,sustained:moving.length,
        depth_count:new Set(moving.map(r=>r.depth_mm)).size,directions:new Set(moving.map(r=>r.case.split('_').at(-1))).size,
        longest_near_s:Math.max(...by.tangent.map(r=>+r.longest_moving_near_s))};
    save(scoreFile(name),score);console.log(score);
}
if(process.argv[2]==='baselines'){
    for(const name of phases.slice(0,2))await screen(name);
}else if(process.argv[2]==='candidates'){
    for(const name of phases.slice(2))await screen(name);
    const [a,b,...arms]=phases.map(n=>read(scoreFile(n)));
    const floor=Math.max(a.approaches,b.approaches);
    const eligible=arms.filter(r=>r.interior===6 && r.approaches>=floor && r.depth_count===3 && r.directions===2)
        .sort((x,y)=>y.sustained-x.sustained || y.approaches-x.approaches || y.interior_cells-x.interior_cells);
    save(path.join(data,'selection.json'),{approach_floor:floor,selected:eligible[0]??null,gate:'6 interiors, retained approaches and 15 s tangent swims at all depths in both directions across cases'});
}else if(process.argv[2]==='held-out'){
    const selection=read(path.join(data,'selection.json'));
    const files=depths.flatMap(mm=>['ccw','cw'].map(s=>path.join(prior,String(mm),'parallel_'+s+'-fork.bin')));
    const out=path.join(data,'held-out');mkdirSync(out);
    save(path.join(out,'bindings.json'),{frozen_selection:selection,evaluator:hash(free),states:files.map(f=>({path:path.relative(repo,f),sha256:hash(f)})),actors:phases.map(n=>hash(actor(n))),gait:hash(gait),motor:hash(motor)});
    for(const name of phases){
        const file=path.join(out,name+'.csv'),start=performance.now();
        try{
            await execute(free,[gait,motor,actor(name),file,...files],{cwd:repo,windowsHide:true,timeout:60000});
            assert.equal(csv(file).length,102);
            save(file+'.receipt.json',{code:0,wall_s:(performance.now()-start)/1000,sha256:hash(file)});
        }catch(e){save(file+'.failed.json',{code:e.code,stderr:e.stderr,signal:e.signal});throw e;}
    }
}else throw Error('Specify baselines, candidates or held-out');

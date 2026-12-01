import assert from 'node:assert/strict';
import {execFileSync} from 'node:child_process';
import {cpSync,existsSync,mkdirSync,readdirSync,readFileSync} from 'node:fs';
import path from 'node:path';
import {repo,hash,evaluate} from './shore-boundary-run.mjs';
import {csv} from './publication.mjs';

process.env.CUDARL_CHOOSER_STUDY='shore-practice-v1';
const {study,archive,read,save,actorAt,depths}=await import('./maneuver-selection.mjs');
const release=path.join(archive,'../pond-flexible-tail-local-bed-v3/release');
const previous=path.join(archive,'../pond-flexible-tail-dual-forecast-v1/data/block-8/actor.bin');
const states=read(path.join(release,'archived-states.json'));
for(const s of states)assert.equal(hash(path.join(repo,s.archive)),s.sha256);
const bind=new Map(states.map(r=>[r.source,r.archive]));
const f=(...p)=>path.join(study,...p);
const archiveFile=(file,to)=>{
    const target=path.join(archive,to);mkdirSync(path.dirname(target),{recursive:true});
    if(!existsSync(target))cpSync(file,target,{errorOnExist:true,force:false});
    assert.equal(hash(target),hash(file));
};
const data=f('forecasts.csv');
const byAction=new Map(csv(data).map(r=>[r.state+'@'+r.action,r]));
const outcomes=new Map();
for(const name of readdirSync(release).filter(x=>/^candidate-.*\.csv$/.test(x))){
    for(const row of csv(path.join(release,name))){
        const key=bind.get(row.state)+'@'+row.action;
        assert(byAction.has(key));const entry=outcomes.get(key)??{};
        entry[row.continuation]=+row.guard===0;outcomes.set(key,entry);
    }
}
const cal={only_held:[0,0],only_release:[0,0],held:{false_safe:0,stops:0,false_stop:0,completions:0},pulse:{false_safe:0,stops:0,false_stop:0,completions:0}};
assert.equal(outcomes.size,450);
for(const [key,physical] of outcomes){
    const row=byAction.get(key);
    const h=+row.held_mm>0,p=+row.pulse_mm>0;
    for(const [name,safe] of [['held',h],['pulse',p]]){
        const c=cal[name];
        if(physical[name]){c.completions++;c.false_stop+=Number(!safe);}
        else{c.stops++;c.false_safe+=Number(safe);}
    }
    if(physical.held===physical.pulse)continue;
    const a=physical.held?cal.only_held:cal.only_release;a[1]++;a[0]+=Number(h===physical.held && p===physical.pulse);
}
const range=a=>[Math.min(...a),Math.max(...a)];
function actorWeights(file){
    const b=readFileSync(file);
    const parameters=65*32+32+32*15+15,base=b.length-parameters*4;
    assert.equal(b.readBigUInt64LE(0),0x31504B434C524443n);
    assert.equal(b.readUInt32LE(24),0x48435446);
    assert.equal(b.readUInt32LE(36),65);assert.equal(b.readBigUInt64LE(base-8),BigInt(parameters));
    return Array.from({length:parameters},(_,i)=>b.readFloatLE(base+4*i));
}
const mean=(a,key)=>a.reduce((sum,r)=>sum+(+r[key]),0)/a.length;
const placements=csv(f('preflight/tangents.csv'));
const result={calibration:cal,placement:{count:placements.length,
    gap_mm:range(placements.map(r=>+r.clearance_mm)),speed_mm_s:range(placements.map(r=>+r.speed_mm_s)),
    tangent_error_deg:range(placements.map(r=>+r.signed_deviation_deg)),
    sides:depths.map(mm=>[mm,...[-1,1].map(sign=>placements.filter(r=>+r.depth_mm===mm && +r.side===sign).length)])},
    probes:{},forecast_weights:{},curves:[],episodes:{},transitions:{},steering:{},timing:{},publication:read(f('qualification/decision.json'))};
const frozen=actorWeights(previous);
assert.deepEqual(actorWeights(f('preflight/parent-actor.bin')),frozen);
const updates=readdirSync(study).filter(n=>/^block-\d+$/.test(n)).map(n=>+n.slice(6)).sort((a,b)=>a-b);
for(const label of ['original','initial',...updates.map(u=>'update-'+u)]){
    const u=label.startsWith('update-')?+label.slice(7):0;
    const actor=u?actorAt(u):label==='original'?previous:f('preflight/parent-actor.bin');
    const score=read(f('selection',label,'score.json'));
    result.curves.push(score);
    assert.equal(score.actor_sha256,hash(actor));
    const influence=f('influence-'+label+'.csv');
    if(!existsSync(influence))execFileSync(f('native/Release/dual_forecast_audit.exe'),['influence',influence,actor,...states.map(r=>r.archive)],{cwd:repo,timeout:15000});
    result.probes[label]=[0,1,2,3].map(i=>{
        const rows=csv(influence).filter(r=>+r.probe===i);assert.equal(rows.length,30);
        return {probe:['zero_held','zero_pulse','zero_both','swap_directions'][i],changes:rows.filter(r=>r.decision!==r.perturbed).length,
            mean_total_variation:mean(rows,'tv'),max_total_variation:Math.max(...rows.map(r=>+r.tv)),
            mean_logit_margin:mean(rows,'margin_logit'),mean_feature_span:mean(rows,'feature_span'),
            p_straight:mean(rows,'p_straight'),ablated_p_straight:mean(rows,'p_straight_perturbed')};
    });
    archiveFile(influence,'data/'+path.basename(influence));
    if(u){
        const parameters=actorWeights(actor);
        result.forecast_weights[label]=[35,50].map(first=>{
            let change=0,changed=0;
            for(let row=0;row<32;++row)for(let j=first;j<first+15;++j){
                const k=row*65+j,d=parameters[k]-frozen[k];change+=d*d;changed+=Number(d!==0);
            }
            return {first_input:first,changed_of_480:changed,rms_delta:Math.sqrt(change/480)};
        });
        const block='block-'+u;
        for(const file of ['updates.csv','lessons.csv','maneuver-rewards.csv','result.json','receipt.json'])
            archiveFile(f(block,file),'data/'+block+'/'+file);
        archiveFile(actor,'data/'+block+'/actor.bin');
        const r=read(f(block,'result.json'));
        result.transitions[label]=r.depth_samples;
        result.timing[label]=read(f(block,'receipt.json')).wall_s;
        const lessons=csv(f(block,'lessons.csv'));
        for(const row of lessons){
            const mm=row.depth_mm,s=result.episodes[mm]??={};
            for(const key of ['tangent_decisions','starting_decisions','starts_in_band','decisions_in_band','credited_decisions','credit_sum'])
                s[key]=(s[key]??0)+(+row[key]);
        }
    }
    for(const mm of depths)for(const mode of ['open','tangent'])for(const name of ['cases.csv','starts.csv'])
        archiveFile(f('selection',label,mode,String(mm),name),['data/selection',label,mode,String(mm),name].join('/'));
    if(label==='original'||u===updates.at(-1)){
        const diagnostic=f('native/Release/shore_practice_trace.exe');
        const audit={straightened:0,continued_turn:0,reversed:0,started_turn:0,continued_straight:0};
        for(const mm of depths){
            const dir=f('traced',label,String(mm));
            if(!existsSync(dir+'.receipt.json'))await evaluate(actor,mm,dir,'--tangent-screen',0x6c11261b,100,diagnostic);
            const receipt=read(dir+'.receipt.json');assert.equal(receipt.code,0);assert.equal(receipt.inputs[3].hash,hash(actor));
            assert.equal(hash(path.join(dir,'cases.csv')),hash(f('selection',label,'tangent',String(mm),'cases.csv')));
            for(const file of readdirSync(path.join(dir,'traces')).filter(x=>x.endsWith('.csv'))){
                const decisions=csv(path.join(dir,'traces',file)).filter(r=>r.event==='decision');
                for(let j=1;j<decisions.length;++j){
                    const r=decisions[j];if(+r.clearance_bound_mm<=0||+r.clearance_bound_mm>20)continue;
                    const a=Math.sign(+decisions[j-1].action%5-2),b=Math.sign(+r.action%5-2);
                    audit[a===0?(b===0?'continued_straight':'started_turn'):b===0?'straightened':a===b?'continued_turn':'reversed']++;
                }
            }
        }
        result.steering[label]=audit;
    }
}
for(const name of ['tangents.csv','maneuver-inputs.json','moving-geometry.json','parent-import.json','curriculum-preflight.json'])
    archiveFile(f('preflight',name),'data/preflight/'+name);
for(const file of ['selection/selected.json','selection/candidate-bindings.json','qualification/decision.json','forecasts.csv'])
    archiveFile(f(file),'data/'+file);
save(path.join(archive,'results.json'),result);
console.log(JSON.stringify(result));

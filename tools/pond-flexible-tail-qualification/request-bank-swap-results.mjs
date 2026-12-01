import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import {repo,hash,gait,motor,fixture} from './shore-boundary-run.mjs';
import {csv} from './publication.mjs';

const research=path.join(repo,'assets/research-evidence');
const root=path.join(research,'pond-flexible-tail-step-two-bank-diagnostic-v1');
const early=path.join(research,'pond-flexible-tail-request-early-v1/data');
const previous=path.join(research,'pond-flexible-tail-request-diagnostic-v1');
const credit=path.join(root,'credit');
const read=file=>JSON.parse(fs.readFileSync(file,'utf8'));
const numeric=file=>csv(file).map(row=>Object.fromEntries(Object.entries(row).map(([k,v])=>[k,Number(v)])));
const sum=x=>x.reduce((s,n)=>s+n,0),mean=x=>sum(x)/x.length;
const discount=.994,lambda=.98;
const components=['transport','visit','regional','stall','stop','tangent'];
const protectedFiles=[...read(path.join(early,'bindings.json')),...read(path.join(early,'checkpoint-hashes.json'))];
for(const b of protectedFiles)assert.equal(hash(path.resolve(repo,b.file)),b.sha256,b.file);
const physicalDir=(p,mode)=>path.join(root,'physical','step-'+p,mode,mode==='baseline'?'':'assessment');
const caseName='approach_ccw';
const traces=dir=>path.join(dir,'traces',caseName+'.csv');
const steps=numeric(path.join(credit,'continuations--1.csv'));
const source=numeric(path.join(previous,'replay/reconstructed.csv'));
const advMean=mean(source.map(r=>r.raw)),advSD=Math.sqrt(mean(source.map(r=>(r.raw-advMean)**2)));
assert(source.every(r=>Math.abs((r.raw-advMean)/advSD-r.norm)<1e-5));

function outcome(rows){
    const end=rows.at(-1),first=rows[0];
    const discounted=(f,d)=>sum(rows.map((r,i)=>d**i*f(r)));
    const part=Object.fromEntries(components.map(k=>[k,discounted(r=>r[k],discount)]));
    const earned=discounted(r=>r.reward,discount);
    assert(Math.abs(earned-sum(Object.values(part)))<.0001);
    const gae=(v,next)=>discounted(r=>r.reward+discount*r[next]-r[v],discount*lambda);
    const raw=gae('V','Vnext'),raw0=gae('V0','V0next');
    return {n:rows.length,stop:end.fault!==0,earned,undiscounted:sum(rows.map(r=>r.reward)),
        components:part,V:first.V,raw_gae:raw,collection_critic_gae:raw0,
        normalized_with_collection_stats:(raw0-advMean)/advSD,
        bootstrapped_return:earned+discount**rows.length*end.Vnext};
}
const branches=[],before=[];
for(const p of [1,2]){
    const baseline=physicalDir(p,'baseline'),fixtureDir=path.join(early,'screen','step-'+p,'approach/75');
    for(const file of ['starts.csv','cases.csv','initial-physical-states.bin'])
        assert.equal(hash(path.join(baseline,file)),hash(path.join(fixtureDir,file)));
    const initial=csv(traces(baseline)).find(x=>x.event==='decision');
    before.push(initial);
    assert.equal(+initial.control,40);assert.equal(+initial.action,p===1?9:4);
    for(const [a,mode] of [[p===1?9:4,'baseline'],[p===1?4:9,'speed']]){
        const dir=physicalDir(p,mode),duplicate=physicalDir(p,mode==='baseline'?'rate':'both');
        assert.equal(hash(traces(dir)),hash(traces(duplicate)));
        const trace=csv(traces(dir)),actions=trace.filter(r=>r.event==='decision');
        const result=csv(path.join(dir,'cases.csv')).find(r=>r.case===caseName);
        const rows=steps.filter(r=>r.policy===p&&r.first===a);
        assert.deepEqual(actions.map(r=>+r.action),rows.map(r=>r.action));
        for(const [i,r] of rows.entries()){
            const ref=i+1<actions.length?actions[i+1]:trace.at(-1);
            assert(Math.abs(r.substeps/800+.8-Number(ref.time_s))<1e-6);
            for(const [k,v] of [['x','x_m'],['y','y_m'],['z','z_m'],['rolling_mm_s','rolling_speed_mm_s'],['shore_gap_mm','clearance_bound_mm']])
                assert(Math.abs(r[k]-Number(ref[v]))<.00003);
        }
        const end=rows.at(-1),first=rows[0],short=outcome(rows.slice(0,24));
        branches.push({policy:p,first_action:a,speed_request:a===9?8:6,turn_request:8,
            end_s:+result.simulated_s,guard_min_mm:+result.min_clearance_mm,
            last_accepted_shore_bound_mm:end.shore_gap_mm,stall_s:+result.max_stall_controls*.02,
            cells:+result.unique_cells,end_x_mm:1000*end.x,end_z_mm:1000*end.z,
            first_request:{p:first.p,course_change_deg:first.turn_deg,mean_course_rate:first.turn_deg/.8,
                mean_speed:first.path_mm/.8,rolling_end:first.rolling_mm_s,
                body_heading_deg:first.facing,target_heading_deg:first.heading,course_deg:first.course,
                x_mm:1000*first.x,z_mm:1000*first.z,min_guard_mm:first.min_motor_gap_mm,reward:first.reward},
            credit_window:short,full_earned:outcome(rows).earned,full_undiscounted:sum(rows.map(r=>r.reward))});
    }
}
for(const k of ['x_m','y_m','z_m','heading_x','heading_z','rolling_speed_mm_s','actual_COM_speed_mm_s','clearance_bound_mm'])
    assert.equal(before[0][k],before[1][k]);

const sampled=[],paired=[];
for(const p of [1,2]){
    const byAction={4:[],9:[]};
    for(let rep=0;rep<32;++rep){
        const records=numeric(path.join(credit,'continuations-'+rep+'.csv')).filter(r=>r.policy===p);
        for(const a of [4,9])byAction[a].push(outcome(records.filter(r=>r.first===a)));
    }
    for(const a of [4,9]){
        const all=byAction[a],avg=k=>mean(all.map(x=>x[k]));
        sampled.push({policy:p,action:a,stops:all.filter(x=>x.stop).length,n:all.length,earned:avg('earned'),
            raw_gae:avg('raw_gae'),collection_critic_gae:avg('collection_critic_gae'),
            components:Object.fromEntries(components.map(k=>[k,mean(all.map(x=>x.components[k]))]))});
    }
    const diffs=byAction[9].map((v,i)=>v.earned-byAction[4][i].earned),d=mean(diffs);
    const se=Math.sqrt(sum(diffs.map(x=>(x-d)**2))/(31*32));
    paired.push({policy:p,delta_8_minus_6:d,approx_95pct_paired_t:[d-2.0395*se,d+2.0395*se],
        both_safe:byAction[9].filter((v,i)=>!v.stop&&!byAction[4][i].stop).length,
        only_8_safe:byAction[9].filter((v,i)=>!v.stop&&byAction[4][i].stop).length,
        only_6_safe:byAction[9].filter((v,i)=>v.stop&&!byAction[4][i].stop).length});
}

const observations=numeric(path.join(credit,'inputs.csv')).map(r=>r.value);
const minibatch=new Set(numeric(path.join(credit,'minibatch-2.csv')).map(r=>r.row));
const rollout=fs.readFileSync(path.join(early,'training/rollout.bin'));
assert.equal(rollout.readBigUInt64LE(36),24576n*65n);assert.equal(minibatch.size,1024);
const train=numeric(path.join(research,'pond-flexible-tail-request-selection-v1/data/training/request-decisions-1.csv'));
const moving=[];
for(const [i,r] of train.entries()){
    assert.equal(1024*r.slot+r.lane,i);
    if(r.depth_mm!==75 || Math.floor(r.lane/2)%8>=2)continue;
    const rms=Math.sqrt(mean(observations.map((v,k)=>(v-rollout.readFloatLE(44+4*(i*65+k)))**2)));
    moving.push({row:i,action:r.action,rms,raw:r.advantage,in_batch:minibatch.has(i)});
}
moving.sort((a,b)=>a.rms-b.rms);
const closest=moving.slice(0,32),inBatch=moving.filter(r=>r.in_batch);
const counts=rows=>Object.fromEntries([4,9].map(a=>{
    const selected=rows.filter(r=>r.action===a);
    return [a,{draws:selected.length,mean_raw:selected.length?mean(selected.map(r=>r.raw)):null}];
}));
const exposure={training_moving_75:moving.length,second_batch_moving_75:inBatch.length,
    closest32_actions:counts(closest),closest32_in_minibatch:closest.filter(r=>r.in_batch),
    second_batch_all_moving_75:counts(inBatch),nearest_rms:moving[0].rms,furthest_of_32_rms:closest[31].rms,closest};
const output={case:caseName,depth_mm:75,seed:1833833067,initial_decision:before,branches,sampled,paired,exposure,
    hash_motor:hash(motor),hash_gait:hash(gait),hash_fixture:hash(fixture(75)),
    collection_adv_mean:advMean,collection_adv_sd:advSD,
    optimizer_steps_this_diagnostic:0,gamma:discount,lambda,duration_s:19.2};
fs.writeFileSync(path.join(root,'results.json'),JSON.stringify(output,null,2)+'\n',{flag:'wx'});
console.log(JSON.stringify({branches:branches.map(r=>[r.policy,r.first_action,r.credit_window.earned,r.credit_window.raw_gae,r.full_earned]),
    paired,exposure:{...exposure,closest:undefined}}));

import assert from 'node:assert/strict';
import {execFile} from 'node:child_process';
import {mkdirSync,writeFileSync,readFileSync} from 'node:fs';
import path from 'node:path';
import {promisify} from 'node:util';
import {repo,fixture,gait,motor,hash} from './shore-boundary-run.mjs';
import {csv} from './publication.mjs';

const run=promisify(execFile);
const study=path.join(repo,'build/flexible-tail/shore-practice-v1');
const out=path.join(repo,'assets/research-evidence/pond-flexible-tail-shore-practice-v1/release-diagnostic');
const exe=path.join(study,'native/Release/shore_practice_forks.exe');
const actor=path.join(study,'training/actor-8.bin');
const session=path.join(study,'block-8/latest.checkpoint');
const seed=0x6c11261b;
const depths=[72,75,80], names=['parallel_ccw','parallel_cw'];
const save=(name,data)=>writeFileSync(name,JSON.stringify(data,null,2)+'\n',{flag:'wx'});
mkdirSync(out);
const deployment=JSON.parse(readFileSync(path.join(repo,'flexible-tail-preview/live_data/exploration-deployment.json')));
const bindings=[exe,actor,session,gait,motor,...depths.map(fixture)].map(p=>({path:path.relative(repo,p),sha256:hash(p)}));
save(path.join(out,'protocol.json'),{seed,depths,names,fork_control:120,decision_s:.8,followup_decisions:20,
    forced_straight_decisions:[0,1,3],speed:'first greedy request for forced portion',continuation:'greedy +8',
    max_native_processes:3,deadline_each_s:30,physics_substep_cap:806400,training_updates:0,bindings});

async function depthForks(mm) {
    const dir=path.join(out,String(mm));
    const start=performance.now();
    const args=[gait,motor,actor,fixture(mm),dir,'0','--tangent-release',String(seed),session];
    try {
        const {stdout,stderr}=await run(exe,args,{cwd:repo,timeout:30000,windowsHide:true});
        save(dir+'.receipt.json',{wall_s:(performance.now()-start)/1000,code:0,stdout,stderr});
    } catch(e) {
        save(dir+'.receipt.json',{wall_s:(performance.now()-start)/1000,code:e.code,signal:e.signal,stdout:e.stdout,stderr:e.stderr});
        throw e;
    }
    const archived=path.join(study,'traced/update-8',String(mm));
    assert.equal(hash(path.join(dir,'cases.csv')),hash(path.join(archived,'cases.csv')));
    const result=[];
    for(const name of names) {
        const original=new Map(csv(path.join(archived,'traces',name+'.csv')).filter(r=>r.event==='decision').map(r=>[+r.control,r]));
        const rows=csv(path.join(dir,name+'-forks.csv'));
        const reference=original.get(120);
        for(const forced of [0,1,3]) {
            const steps=rows.filter(r=>+r.forced_decisions===forced);
            const last=steps.at(-1);
            assert(last && (steps.length===20 || +last.fault!==0));
            assert.equal(+steps[0].greedy,+reference.action);
            assert(Math.abs(+steps[0].gap_pre_mm-reference.clearance_bound_mm)<.00001);
            let maxDifference=0;
            for(const [i,s] of steps.entries()){
                assert.equal(+s.step,i);
                assert.equal(+s.action,i<forced?Math.floor(+reference.action/5)*5+2:+s.greedy);
                if(forced===0) {
                    const paired=original.get(120+40*(i+1));
                    assert.equal(+s.action,+original.get(120+40*i).action);
                    maxDifference=Math.max(maxDifference,Math.hypot(s.post_x-paired.x_m,s.post_y-paired.y_m,s.post_z-paired.z_m));
                }
            }
            assert(maxDifference<1.e-7);
            result.push({depth_mm:mm,name,forced_decisions:forced,first_action:+reference.action,
                first_free_action:steps[forced] ? +steps[forced].action:null,initial_gap_mm:+steps[0].gap_pre_mm,
                initial_speed_mm_s:+reference.actual_COM_speed_mm_s,p_straight:+steps[0].p_straight,
                discounted_reward:+last.discounted_return,initial_V:+steps[0].V_pre,endpoint_bootstrap:+last.bootstrap,
                estimated_return:+last.discounted_return + +last.bootstrap,near_whole_decision_s:steps.filter(r=>+r.whole_decision_near).length*.8,
                tangent_reward:steps.reduce((sum,r,i)=>sum+(+r.tangent)*.994**i,0),fault:+last.fault,
                steps:steps.length,substeps:steps.reduce((sum,r)=>sum+Number(r.substeps),0),
                max_greedy_replay_com_difference_m:forced===0?maxDifference:null});
        }
    }
    return result;
}
const jobs=await Promise.allSettled(depths.map(depthForks));
for(const r of jobs)if(r.status==='rejected')throw r.reason;
const cases=jobs.flatMap(r=>r.value);
for(const b of [...bindings,...deployment.files])assert.equal(hash(path.resolve(repo,b.path)),b.sha256.toUpperCase());
save(path.join(out,'results.json'),{cases,decision_forks:18,scope:'finite 16 s reward; endpoint bootstrap shown separately',
    branch_substeps:cases.reduce((n,c)=>n+c.substeps,0),untreated_screen_substeps:18*40*800,
    protected_deployment_files:deployment.files.length});

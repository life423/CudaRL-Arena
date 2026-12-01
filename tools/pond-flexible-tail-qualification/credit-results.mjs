import assert from 'node:assert/strict';
import path from 'node:path';
import {readFileSync,writeFileSync} from 'node:fs';
import {repo,hash} from './shore-boundary-run.mjs';
import {csv} from './publication.mjs';
const data=path.join(repo,'assets/research-evidence/pond-flexible-tail-credit-window-v1/data');
const prior=path.join(data,'../../pond-flexible-tail-shore-practice-v1/release-diagnostic');
const read=p=>JSON.parse(readFileSync(p,'utf8'));
const mean=a=>a.length?a.reduce((s,x)=>s+x,0)/a.length:null;
const reward=r=>+r.base + +r.regional + +r.tangent;
const gamma=.994,lambda=.98,arms=['parent','initial','short','long','entropy'];

// Deferred benefit is measured only on the old, closed diagnostic. No action
// from an intervened trajectory is supplied to the new optimizer or policy.
const old=[];
const rewardsByRelease=[];
for(const mm of [72,75,80])for(const side of ['cw','ccw']){
    const rows=csv(path.join(prior,String(mm),'parallel_'+side+'-forks.csv'));
    const get=f=>{
        const s=rows.filter(r=>+r.forced_decisions===f);
        const sum=(key,g)=>s.reduce((v,r,t)=>v+g**t*Number(r[key]),0);
        return {discounted:+s.at(-1).discounted_return,undiscounted:s.reduce((v,r)=>v+reward(r),0),
            tangent:sum('tangent',gamma),regional:sum('regional',gamma),base:sum('base',gamma)};
    };
    const ref=get(0);
    for(const f of [1,3]){
        const v=get(f);
        rewardsByRelease.push({mm,side,f,...Object.fromEntries(Object.keys(v).map(k=>[k,v[k]-ref[k]]))});
    }
}
for(const n of [8,16,20])for(const l of [.98,1]){
    let correct=0,benefitMissed=0,rewardOnly=0;
    for(const mm of [72,75,80])for(const side of ['cw','ccw']){
        const rows=csv(path.join(prior,String(mm),'parallel_'+side+'-forks.csv'));
        const signals=[0,1,3].map(f=>{
            const steps=rows.filter(r=>+r.forced_decisions===f);
            return {earned:+steps.at(-1).discounted_return,early:+steps[n-1].discounted_return,
                a:steps.slice(0,n).reduce((s,r,i)=>s+(gamma*l)**i*(reward(r)+gamma*r.V_post-r.V_pre),0)};
        });
        for(const s of signals.slice(1)){
            const delta=s.earned-signals[0].earned,adv=s.a-signals[0].a;
            correct+=delta*adv>0;benefitMissed+=delta>0&&adv<0;rewardOnly+=delta*(s.early-signals[0].early)>0;
        }
    }
    old.push({n,l,agreement_of_12:correct,missed_of_8_beneficial:benefitMissed,reward_only_agreement:rewardOnly});
}
const R=csv(path.join(data,'on-policy.csv'));
assert.equal(R.length,24576);
const calibration={};
function accumulate(key,V,target8,target24,reference) {
    const d=calibration[key]??={n:0,sum_prediction_error:0,abs_value_error:0,abs_short_target_error:0,abs_long_target_error:0};
    d.n++;d.sum_prediction_error+=V-reference;d.abs_value_error+=Math.abs(V-reference);
    d.abs_short_target_error+=Math.abs(target8-reference);d.abs_long_target_error+=Math.abs(target24-reference);
}
for(let lane=0;lane<1024;++lane){
    const buf=Array.from({length:24},(_,t)=>R[1024*t+lane]);
    for(const [t,r] of buf.entries()) {
        assert.equal(+r.step,t);assert.equal(+r.lane,lane);
        const advantage=span=>{
            let a=0,weight=1;
            for(const s of buf.slice(t,t+span)){
                a+=weight*(+s.reward+gamma*s.next_value-s.value);
                if(+s.done)break;
                weight*=gamma*lambda;
            }
            return a;
        };
        let ret=0,w=1,terminal=false,count=0,edge=0,timed=false;
        for(const s of buf.slice(t,t+20)){
            ret+=w*s.reward;w*=gamma;count++;edge=+s.next_value;
            if(+s.done){terminal=!+s.truncated;timed=!!+s.truncated;break;}
        }
        const v=+r.value,s8=v+advantage(8-t%8),s24=v+advantage(24-t);
        if(terminal)accumulate('observed_terminal',v,s8,s24,ret);
        if(terminal || timed || count===20)accumulate('twenty_or_episode_boundary',v,s8,s24,ret+w*edge);
    }
}
for(const d of Object.values(calibration))for(const k of Object.keys(d).filter(x=>x!=='n'))d[k]/=d.n;
const band=R.filter(r=>+r.in_tangent_band);
const expected=a=>({decisions:a.length,natural_straight:a.filter(r=>+r.action%5===2).length,mean_p_straight:mean(a.map(r=>+r.p_straight))});
const counts={by_depth:[72,75,80].map(mm=>({mm,...expected(R.filter(r=>+r.depth_mm===mm))})),
    by_practice:['approach','parallel','interior'].map((p,i)=>({p,...expected(R.filter(r=>+r.practice===i))})),inside_tangent_band:expected(band)};
const held={};
for(const arm of arms){
    const rows=csv(path.join(data,'held-out',arm+'.csv'));
    const trials=rows.filter(r=>+r.replicate>=0),greedy=rows.filter(r=>+r.replicate<0);
    const score=rs=>({paths:rs.length,finishes:rs.filter(r=>!+r.fault&&+r.decisions===20).length,
        decisions:rs.reduce((n,r)=>n+Number(r.decisions),0),straight:rs.reduce((n,r)=>n+Number(r.straight),0),
        releases:rs.reduce((n,r)=>n+Number(r.releases),0),paths_with_release:rs.filter(r=>+r.releases>0).length,
        achieved_15s:rs.filter(r=>!+r.fault&&+r.longest_moving_near_s>=15).length,
        mean_longest_s:mean(rs.map(r=>+r.longest_moving_near_s)),mean_entry_p_straight:mean(rs.map(r=>+r.p_straight))});
    held[arm]={greedy:score(greedy),stochastic:score(trials),by_state:[0,1,2,3,4,5].map(i=>score(trials.filter(r=>+r.state===i)))};
}
for(const b of read(path.join(data,'bindings.json')))assert.equal(hash(path.join(repo,b.file)),b.sha256);
for(const f of read(path.join(repo,'flexible-tail-preview/live_data/exploration-deployment.json')).files)assert.equal(hash(path.join(repo,f.path)),f.sha256);
const result={historical_forks:old,reward_components:rewardsByRelease,on_policy_value_checks:calibration,training:counts,arms:csv(path.join(data,'arms.csv')),
    screens:arms.map(n=>read(path.join(data,'screen',n,'score.json'))),selection:read(path.join(data,'selection.json')),free_heldout:held};
writeFileSync(path.join(data,'summary.json'),JSON.stringify(result,null,2)+'\n',{flag:'wx'});

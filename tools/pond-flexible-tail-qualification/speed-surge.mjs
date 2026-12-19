// Offline speed and credit-window replay verification. No optimizer or application writes.
import {readFileSync,writeFileSync} from 'node:fs';
import {join} from 'node:path';
import assert from 'node:assert/strict';
import {csv} from './publication.mjs';
import {repo,hash} from './shore-boundary-run.mjs';

const base=join(repo,'assets/research-evidence');
const root=join(base,'pond-flexible-tail-speed-surge-v1');
const original=join(base,'pond-flexible-tail-overlap-v1/continuous/traces');
const reversal=join(base,'pond-flexible-tail-overlap-escape-v1/replay/paths/74240-14.csv');
const json=f=>JSON.parse(readFileSync(f,'utf8').replace(/^\uFEFF/,''));
const hashes={};
const read=k=>{
    const file=join(root,k+'.csv');hashes[k]=hash(file);
    return csv(file);
};
const numeric=k=>read(k).map(row=>Object.fromEntries(Object.entries(row).map(([k,x])=>{
    assert(x.trim()&&Number.isFinite(+x),k);return [k,+x];
})));
const near=(x,y,tol=.0001)=>assert(Math.abs(x-y)<tol,`${x} vs ${y}`);
const sum=(arr,f)=>arr.reduce((s,v)=>s+Number(f(v)),0);
for(const [part,tool] of [['readout','speed-surge'],['sensitivity','speed-reliability']]){
    const r=json(join(root,part,'receipt.json'));
    assert.equal(r.optimizer_steps,0);
    assert.equal(hash(join(repo,'tools/pond-flexible-tail-chooser',tool+'.cpp')),r.source);
    for(const p of r.inputs)assert.equal(hash(join(repo,p.file)),p.sha256,p.file);
}
const runs={};
let godot;
for(const name of ['godot_rest','northeast','west','southwest']){
    const rows=numeric('readout/endurance_'+name);
    const ref=csv(join(original,'endurance_'+name+'.csv')).filter(x=>x.event==='decision');
    assert.equal(rows.length,ref.length);
    for(const [i,r] of rows.entries()){
        const y=ref[i];
        assert.equal(r.control,+y.control);assert.equal(r.action,+y.action);
        near(r.inst,y.actual_COM_speed_mm_s);near(r.clearance_mm,y.clearance_bound_mm);
        near(r.x,y.x_m,1e-7);near(r.z,y.z_m,1e-7);
        for(let j=0;j<15;++j)near(r['z'+j],y['logit'+j],1e-6);
        near(r.x4*8,r.beat);
        if(r.valid)near(r.x28*180,r.error);
    }
    const held=rows.filter(r=>r.action===10);
    runs[name]={decisions:rows.length,held:held.length,over20:held.filter(r=>r.inst>20).length,
        wraps:rows.filter((x,i)=>i&&x.valid&&rows[i-1].valid&&Math.abs(x.error-rows[i-1].error)>300).map(r=>r.time_s)};
    if(name==='godot_rest')godot=rows;
}
const actual=numeric('readout/actual'),safe=numeric('readout/reversal');
const checkpoints=csv(reversal).filter(r=>+r.control<75600);
for(const r of checkpoints){
    const s=safe.find(x=>x.control===+r.control);
    assert.equal(s.action,+r.issued);near(s.inst_speed,r.com_speed_mm_s);
}
const macros=csv(join(original,'endurance_godot_rest.csv')).filter(r=>r.event==='macro'&&+r.control>=73520);
assert.equal(actual.length,macros.length);
for(const [i,r] of actual.entries()){
    assert.equal(r.control,+macros[i].control);near(r.inst_speed,macros[i].actual_COM_speed_mm_s);
    if(i+1<actual.length)near(r.next_speed,actual[i+1].inst_speed);
    assert.equal(r.action,10);
}
const effects=(data,start,end)=>{
    const v=data.filter(r=>r.time_s>=start&&r.time_s<end);
    assert(v.every(r=>r.samples===64&&!r.fault));near(v.length*.08,end-start);
    const x=sum(v,r=>r.impulse_x_nNs),z=sum(v,r=>r.impulse_z_nNs);
    const dx=sum(v,r=>r.dp_x_nNs),dz=sum(v,r=>r.dp_z_nNs);
    return {start,end,meanRootPower_uW:sum(v,r=>r.work_nJ)/1000/(end-start),meanWaterDissipation_uW:sum(v,r=>r.drag_nJ)/1000/(end-start),
        waterImpulse_nNs:[x,z],momentumChange_nNs:[dx,dz],residualFraction:Math.hypot(dx-x,dz-z)/Math.hypot(dx,dz),
        maxTorque_uNm:Math.max(...v.map(r=>r.peak_uNm)),limited:sum(v,r=>r.limited),
        speedBefore:v[0].inst_speed,speedAfter:v.at(-1).next_speed};
};
const windows=[[1499.52,1501.84],[1501.84,1504.16],[1501.6,1504],[1504,1510.4]];
const physics=windows.map(([l,h])=>({actual:effects(actual,l,h),reversal:effects(safe,l,h)}));
const probes=numeric('sensitivity/freshness'),checks=[];
for(const start of [75000,75080]){
    const tests=numeric('readout/held-'+start);
    for(let action=0;action<15;action++){
        const r=probes.filter(x=>x.start===start&&x.action===action);
        const original=tests.filter(x=>x.action===action&&!x.fault);
        assert.equal(r.length,original.length);
        for(const [i,q] of r.entries()){
            near(q.speed,original[i].speed);near(q.error,original[i].error);assert.equal(q.control,original[i].control);
        }
        const cross=r.find((x,i)=>i&&Math.abs(x.error-r[i-1].error)>300);
        const first=r.find(x=>x.speed>20);
        checks.push({start:start/50,action,speed:original[0].request,rate:original[0].rate,
            crossed_s:cross?cross.control/50:null,over20_s:first?first.control/50:null,
            peak:Math.max(...r.map(x=>x.speed)),staleBefore20:r.filter(x=>!x.fresh&&(!first||x.control<first.control)).length});
    }
}
const states=godot.slice(-51),responses=read('sensitivity/responses'),sensitivity={};
for(const name of new Set(responses.map(x=>x.scenario))){
    const rows=responses.filter(x=>x.scenario===name);
    assert.equal(rows.length,states.length);
    rows.forEach((x,i)=>{assert.equal(+x.control,states[i].control);if(name==='original')near(x.score_10,states[i].z10);});
    sensitivity[name]={rows:rows.length,changed:sum(rows,x=>+x.action!==10)};
}
const forecast=states.map(r=>{
    const seconds=1510.4-r.time_s;
    const valid=r.valid&&seconds>0&&seconds<=24;
    return {time:r.time_s,action:r.action,inst:r.inst,beat:r.beat,error:r.error,heldGap:r.held_mm,pulseGap:r.pulse_mm,
        predictedAtLastDecision:valid?r.forecast_v_inf+(r.beat-r.forecast_v_inf)*Math.exp(-seconds/r.forecast_tau):null};
});
const seam=numeric('readout/seam').filter(x=>x.t===1501.76);
const results={hashes,runs,physics,checks,sensitivity,forecast,seam};
const output=JSON.stringify(results,null,2)+'\n';
if(process.argv.includes('--save'))writeFileSync(join(root,'results.json'),output,{flag:'wx'});
else assert.equal(readFileSync(join(root,'results.json'),'utf8').replaceAll('\r',''),output);
console.log(JSON.stringify({runs,sensitivity,physics:physics[2]}));

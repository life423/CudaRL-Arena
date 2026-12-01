import {execFile} from 'node:child_process';
import {promisify} from 'node:util';
import fs from 'node:fs';
import path from 'node:path';
import assert from 'node:assert/strict';
import {repo,hash} from './shore-boundary-run.mjs';
import {csv} from './publication.mjs';
const old=path.join(repo,'assets/research-evidence/pond-flexible-tail-request-selection-v1/data/screen');
const out=path.join(old,'../../../pond-flexible-tail-request-diagnostic-v1/development');
const native=path.join(repo,'build/flexible-tail/request-diagnostic-v1/native/Release/request_development_trace.exe');
const run=promisify(execFile),read=f=>JSON.parse(fs.readFileSync(f,'utf8'));
const decision=[];
for(const mm of [72,75,80]){
    const info=read(path.join(old,'update-1/approach',mm+'.receipt.json'));
    for(const arm of ['initial','update-1']){
        const loc=path.join(out,arm,String(mm));
        if(!fs.existsSync(loc)){
            fs.mkdirSync(path.dirname(loc),{recursive:true});
            const args=read(path.join(old,arm,'approach',mm+'.receipt.json')).args;
            args[4]=loc;
            await run(native,args,{cwd:repo,windowsHide:true,timeout:60000});
        }
        for(const f of ['cases.csv','starts.csv'])assert.equal(hash(path.join(loc,f)),hash(path.join(old,arm,'approach',String(mm),f)));
    }
    const dest=path.join(out,'one-choice',String(mm));fs.mkdirSync(dest,{recursive:true});
    const failed=csv(path.join(out,'update-1',String(mm),'cases.csv')).filter(r=>r.fault!=='0'||+r.max_stall_controls>407);
    const tests=failed.map(r=>{
        const trace=arm=>csv(path.join(out,arm,String(mm),'traces',r.case+'.csv')).filter(x=>x.event==='decision');
        const a=trace('initial'),b=trace('update-1');
        const i=b.findIndex((v,i)=>a[i]&&a[i].action!==v.action);assert(i>=0);
        for(const k of ['control','x_m','y_m','z_m','rolling_speed_mm_s','clearance_bound_mm'])assert.equal(a[i][k],b[i][k]);
        return {depth:mm,case:r.case,time:+b[i].time_s,control:+b[i].control,parent:+a[i].action,candidate:+b[i].action,
            entry_speed:+b[i].rolling_speed_mm_s,entry_gap:+b[i].clearance_bound_mm,prior_fault:+r.fault,prior_stall:+r.max_stall_controls};
    });
    fs.writeFileSync(path.join(dest,'one-choice.txt'),tests.map(t=>[t.case,t.control,t.candidate,t.parent].join(' ')).join('\n')+'\n',{flag:'wx'});
    info.args[4]=path.join(dest,'assessment');
    await run(native,info.args,{cwd:repo,windowsHide:true,timeout:60000});
    const result=csv(path.join(info.args[4],'cases.csv'));
    for(const t of tests){const row=result.find(r=>r.case===t.case);decision.push({...t,new_fault:+row.fault,new_stall:+row.max_stall_controls,new_simulated_s:+row.simulated_s});}
}
fs.writeFileSync(path.join(out,'interventions.json'),JSON.stringify(decision,null,2)+'\n',{flag:'wx'});

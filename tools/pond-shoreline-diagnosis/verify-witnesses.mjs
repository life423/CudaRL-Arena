import assert from 'node:assert/strict';
import {existsSync,mkdirSync,readFileSync,writeFileSync} from 'node:fs';
import {execFile} from 'node:child_process';
import {promisify} from 'node:util';
import path from 'node:path';
import {gait,motor,fixture,parent,repo,hash} from '../pond-flexible-tail-qualification/shore-boundary-run.mjs';
const execute=promisify(execFile);
const study='build/flexible-tail/shore-root-cause-v1';
const evidence='assets/research-evidence/pond-flexible-tail-shore-root-cause-v1';
const candidateStudy='assets/research-evidence/pond-flexible-tail-maneuver-room-v1';
const candidate=candidateStudy+'/training/actor-8.bin';
const exe=study+'/diagnostic-build/Release/shore_witness.exe';
const dest=process.argv[2]||study+'/witnesses-native';
function read(file,sep=','){
    const [columns,...data]=readFileSync(file,'utf8').trim().split(/\r?\n/).map(l=>l.split(sep));
    return data.map(row=>{assert.equal(row.length,columns.length);return Object.fromEntries(columns.map((k,i)=>[k,row[i]]));});
}
function csv(file,rows){
    assert(rows.length);const keys=Object.keys(rows[0]);
    writeFileSync(file,[keys,...rows.map(row=>keys.map(k=>row[k]??''))].map(r=>r.join(',')).join('\n')+'\n');
}
const jobs=new Map(),outcomes=[],attempts=[];
for(const [family,forks,states] of [
    ['fixed',study+'/fixed-forks-cpu.csv',study+'/fixed.tsv'],
    ['unseen',study+'/unseen/forks-cpu.csv',study+'/unseen/states.tsv']]) {
    const matrix=read(forks);
    const source=new Map(read(states,'\t').map(row=>[row.id,row]));
    for(const r of matrix){
        const id=r.id.replace(/-c\d+$/,''),fixed=family==='fixed';
        const parts=id.split('-'),group=fixed?[parts[0],parts[1]].join('-'):parts.slice(0,3).join('-');
        const name=fixed?'phase'+r.phase+'-bank1-direction'+(+r.phase===8?'-1':'1'):parts[3];
        const actor=r.owner==='parent'?parent:candidate;
        if(!jobs.has(group))jobs.set(group,{family,group,actor,depth:+r.depth_mm,seed:fixed?null:parts[1],cases:new Map()});
        const j=jobs.get(group);
        let entry=j.cases.get(name);
        if(!entry){entry={id,name,states:new Map()};j.cases.set(name,entry);}
        const at=+r.control;
        if(!entry.states.has(at))entry.states.set(at,[]);
        if(r.plan==='return' && +r.guard===0 && [1,3,10].includes(+r.hold_decisions))
            entry.states.get(at).push({at,action:+r.action,hold:+r.hold_decisions,original:+r.chosen,
                gap:+r.end_gap_mm,file:source.get(r.id).file});
    }
}
const unfrozen=read(evidence+'/unseen/reproduced.csv');
mkdirSync(dest);
const priority=(a,b)=>b.at-a.at || a.hold-b.hold || b.gap-a.gap || a.action-b.action;
for(const j of jobs.values()){
    const folder=dest+'/'+j.group;
    let lines=[];
    for(const [name,c] of [...j.cases]){
        if(j.family==='unseen' && !unfrozen.some(r=>r.replay===j.group&&r.case===name&&+r.fault===2)){j.cases.delete(name);continue;}
        const per=[...c.states.values()].map(options=>options.sort(priority)).filter(v=>v.length);
        // Preserve at least one witness at every eligible sampled time, including early runway.
        // Fill the remaining budget at latest times, then prefer short holds and larger end gaps.
        const first=per.map(v=>v[0]);
        assert(first.length<=45);
        c.plan=[...first,...per.flatMap(v=>v.slice(1)).sort(priority).slice(0,45-first.length)].sort(priority);
        for(const p of c.plan)lines.push([name,p.at,p.hold,p.action,p.original,p.file].join('\t'));
    }
    writeFileSync(folder+'.witness.tsv',lines.join('\n')+'\n',{flag:'wx'});
}
const started=performance.now();
const pending=[...jobs.values()].filter(j=>j.cases.size);
async function processJob(j){
    const folder=dest+'/'+j.group;
    const args=[gait,motor,j.actor,fixture(j.depth),folder,'0',j.seed?'--seeded-bank':'--close-shore'];
    if(j.seed)args.push(j.seed);
    const t=performance.now();
    let status=0,stderr='';
    try {await execute(exe,args,{cwd:repo,timeout:120000,windowsHide:true});}
    catch(err){status=err.code;stderr=err.stderr??String(err);}
    writeFileSync(folder+'.receipt.json',JSON.stringify({args,exe:hash(exe),actor:hash(j.actor),status,stderr,wall_s:(performance.now()-t)/1000},null,2));
    assert(status===0||(!j.seed&&status===1&&!stderr),'Native witness failed: '+j.group+' '+stderr);
    const baseline=read(folder+'/cases.csv');
    for(const c of j.cases.values()){
        const original=baseline.find(r=>r.case===c.name);
        assert.equal(+original.fault,2);
        const prior=j.seed?unfrozen.find(r=>r.replay===j.group&&r.case===c.name):
            read(study+'/'+j.group+'/replay.csv').find(r=>r.phase===c.id.split('-p')[1]);
        assert.equal(+original.simulated_s,+(j.seed?prior.simulated_s:prior.expected_final_s));
        if(j.seed){assert.equal(+original.unique_cells,+prior.unique_cells);assert.equal(+original.max_stall_controls,+prior.max_stall_controls);}
        const resultFile=folder+'/'+c.name+'.witness.csv';
        const rows=existsSync(resultFile)?read(resultFile):[];
        for(const r of rows)attempts.push({id:c.id,...r});
        const win=rows.find(r=>+r.pass===1);
        outcomes.push({id:c.id,family:j.family,case:c.name,original_stop_s:original.simulated_s,
            latest_examined_decision_s:Math.max(...c.states.keys())/50,
            latest_40s_clear_decision_s:c.plan.length?c.plan[0].at/50:null,plans_predeclared:c.plan.length,
            tested_180s:rows.length,passed_180s:Number(Boolean(win)),latest_verified_decision_s:win?+win.control/50:null,
            action:win?.action,hold_s:win?+win.hold*.8:null,unique_cells:win?.unique_cells,
            min_gap_mm:win?.minimum_gap_mm,stall_controls:win?.stall_controls,mean_mm_s:win?.mean_mm_s,
            tilt_deg:win?.tilt_deg,depth_error_mm:win?.depth_error_mm,accepted_substeps:win?.accepted_substeps});
    }
}
await Promise.all(Array.from({length:3},async()=>{while(pending.length)await processJob(pending.shift());}));
outcomes.sort((a,b)=>a.id.localeCompare(b.id));
csv(dest+'/witnesses.csv',outcomes);
csv(dest+'/attempts.csv',attempts);
writeFileSync(dest+'/summary.json',JSON.stringify({wall_s:(performance.now()-started)/1000,attempts:attempts.length,
    attempted_witness_substeps:attempts.reduce((s,r)=>s+(+r.attempted_substeps),0),
    original_stop_cases:outcomes.length,passed:outcomes.filter(r=>r.passed_180s).length,optimizer_updates:0,
    binary:hash(exe),motor:hash(motor),gait:hash(gait),parent:hash(parent),candidate:hash(candidate)},null,2));

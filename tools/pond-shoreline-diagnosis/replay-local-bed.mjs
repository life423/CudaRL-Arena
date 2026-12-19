import assert from 'node:assert/strict';
import {execFile} from 'node:child_process';
import {copyFileSync,existsSync,mkdirSync,readFileSync,writeFileSync} from 'node:fs';
import path from 'node:path';
import {promisify} from 'node:util';
import {repo,gait,motor,parent,fixture,hash} from '../pond-flexible-tail-qualification/shore-boundary-run.mjs';
import {csv,continuousPass,maximumShoreArc} from '../pond-flexible-tail-qualification/publication.mjs';
import {seedPass} from '../pond-flexible-tail-qualification/shore-boundary-publication.mjs';

const execute=promisify(execFile);
const version=process.argv[2]??'v1';
assert(['v1','v2','v3'].includes(version));
const study='local-bed-'+version;
const build=path.join(repo,'build/flexible-tail',study), exe=path.join(build,'native/Release/local_shore_eval.exe');
const assets=path.join(repo,'assets/research-evidence');
const archive=path.join(assets,'pond-flexible-tail-'+study);
const prior=path.join(assets,'pond-flexible-tail-maneuver-room-v1');
const parentArchive=path.join(assets,'pond-flexible-tail-three-depth-exploration-v1/qualification/candidate');
const candidate=path.join(prior,'training/actor-8.bin');
const oldSeed=path.join(assets,'pond-flexible-tail-shore-boundary-v1/evaluation/qualification');
const physical=csv(path.join(archive,'geometry.csv'));
assert.equal(physical.length,{v1:286,v2:330,v3:442}[version]);assert(physical.every(r=>r.pass==='1'));
assert(physical.every(r=>+r.COM_parity_mm<=.0008 && +r.velocity_parity_mm_s<=.0002));
const protectedFiles=JSON.parse(readFileSync(path.join(prior,'protected-inputs.json'),'utf8'));
function protect(){for(const f of protectedFiles)assert.equal(hash(path.join(repo,f.path)),f.sha256);
    assert.equal(hash(candidate),'8A2B6D895A2AEFFE403F45DD7C1163B9A4D3B268AF0040BFAC672625A8D9CC05');}
protect();
const output=path.join(build,'replays'),evidence=path.join(archive,'replays');
mkdirSync(output);mkdirSync(evidence);
const jobs=[],results=[];
for(const [owner,actor] of [['parent',parent],['candidate',candidate]]){
    for(const mm of [72,75,80]){
        jobs.push({owner,actor,mm,mode:'fixed',ref:path.join(owner==='parent'?parentArchive:path.join(prior,'evaluation/qualification/candidate'),'shore-'+mm,'assessment')});
        for(const seed of [2956795942,745152550])jobs.push({owner,actor,mm,seed,mode:'unseen',ref:path.join(owner==='parent'?oldSeed:path.join(prior,'evaluation/qualification'),'seed-'+seed,owner==='parent'?'parent-128':'candidate','depth-'+mm)});
    }
    jobs.push({owner,actor,mm:80,mode:'endurance',ref:owner==='parent'?path.join(parentArchive,'continuous/assessment'):null});
}
const frozenFloors=[185,195,218,201];
async function run({owner,actor,mm,seed,mode,ref}){
    const id=[owner,mm,mode,seed].filter(Boolean).join('-'),out=path.join(output,id);
    const dest=path.join(evidence,id);
    mkdirSync(dest);
    const names=mode==='fixed'?['phase8-bank1-direction-1','phase9-bank1-direction1']:['approach_cw','approach_ccw'];
    const samples=mode==='endurance'?[]:names.flatMap(n=>[40,120,160,200,400,800].map(c=>n+'\t'+c));
    writeFileSync(out+'.capture.tsv',samples.join('\n')+'\n',{flag:'wx'});
    const args=[gait,motor,actor,fixture(mm),out,'0',mode==='fixed'?'--close-shore':mode==='unseen'?'--seeded-bank':'--continuous-coverage'];
    if(seed)args.push(String(seed));
    const start=performance.now();
    let exit=0,stdout='';
    try {stdout=(await execute(exe,args,{cwd:repo,timeout:100000,windowsHide:true})).stdout;}
    catch(e){exit=e.code;stdout=e.stdout; if(e.killed||exit!==1||mode==='unseen'||e.stderr?.trim())throw e;}
    const elapsed=(performance.now()-start)/1000;
    const rows=csv(path.join(out,'cases.csv'));
    const reference=ref?csv(path.join(ref,'cases.csv')):[];
    if(mode!=='endurance'){
        assert.equal(hash(path.join(out,'starts.csv')),hash(path.join(ref,'starts.csv')));
        copyFileSync(path.join(out,'starts.csv'),path.join(dest,'starts.csv'));
    }
    assert.equal(rows.length,mode==='endurance'?4:mode==='fixed'?8:6);
    for(const r of rows){
        assert(['0','2'].includes(r.fault));
        assert.equal(+r.attempted_substeps,+r.accepted_substeps+(r.fault==='2'?1:0));
        if(r.fault==='0')assert.equal(+r.accepted_substeps,mode==='endurance'?1440000:144000);
    }
    const passed=r=>mode==='endurance'?continuousPass(r):seedPass(r);
    const extra=mode==='fixed'?{
        near:rows.filter(r=>passed(r)&&+r.close_time_s>=15).length,
        mean_close_s:rows.reduce((n,r)=>n+(+r.close_time_s),0)/rows.length,
        max_arc_deg:maximumShoreArc(path.join(out,'traces'),rows)
    }:mode==='endurance'?{
        coverage:rows.map(r=>+r.unique_cells),coverage_mean:rows.reduce((a,r)=>a+(+r.coverage_fraction),0)/rows.length,
        stall_s:rows.map(r=>+r.max_stall_controls*.02),individual_floors:rows.every((r,i)=>+r.unique_cells>=frozenFloors[i])
    }:{};
    copyFileSync(path.join(out,'cases.csv'),path.join(dest,'cases.csv'));
    const receipt={id,owner,mode,mm,seed,exit,wall_s:elapsed,actor:hash(actor),fixture_sha256:hash(fixture(mm)),
        input_args:args.map(v=>path.isAbsolute(v)?path.relative(repo,v):v),
        cases_sha256:hash(path.join(out,'cases.csv')),prior:reference.length?reference.filter(passed).length:null,
        pass:rows.filter(passed).length,count:rows.length,stops:rows.filter(r=>r.fault==='2').length,
        lost:reference.filter(r=>passed(r)&&!passed(rows.find(s=>s.case===r.case))).map(r=>r.case),
        gained:reference.filter(r=>!passed(r)&&passed(rows.find(s=>s.case===r.case))).map(r=>r.case),...extra,stdout};
    writeFileSync(path.join(dest,'receipt.json'),JSON.stringify(receipt,null,2));results.push(receipt);
}
const begin=performance.now();
await Promise.all(Array.from({length:2},async()=>{for(;;){const next=jobs.shift();if(!next)return;await run(next);}}));
protect();
const summary={evaluator:hash(exe),geometry_executable:hash(path.join(build,'cuda/Release/local_bed_check.exe')),
    geometry_rows:physical.length,elapsed_s:(performance.now()-begin)/1000,optimizer_updates:0,
    motor:hash(motor),gait:hash(gait),protected_inputs:protectedFiles.length,results:results.sort((a,b)=>a.id.localeCompare(b.id))};
writeFileSync(path.join(archive,'results.json'),JSON.stringify(summary,null,2)+'\n');
console.log(results.map(r=>r.id+' '+r.pass+'/'+r.count+' stops='+r.stops).join('\n'));

import assert from 'node:assert/strict';
import { execFile } from 'node:child_process';
import { promisify } from 'node:util';
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { gait, motor, parent, fixture, repo, hash } from '../pond-flexible-tail-qualification/shore-boundary-run.mjs';
import { csv } from '../pond-flexible-tail-qualification/publication.mjs';

const run = promisify(execFile);
const study = 'build/flexible-tail/shore-root-cause-v1';
const binary = study+'/two-witness-build/Release/shore_witness.exe';
const out = process.argv[2] || study+'/two-action-witnesses';
const candidate = 'assets/research-evidence/pond-flexible-tail-maneuver-room-v1/training/actor-8.bin';
const records = csv(study+'/two-actions.csv').filter(row=>+row.physical_pass && +row.live_seconds===40);
const states = new Map(readFileSync(study+'/fixed.tsv','utf8').trim().split(/\r?\n/).slice(1).map(line=>{
    const parts=line.split('\t');
    return [parts[0],{chosen:parts[5],file:parts[6]}];
}));
mkdirSync(out);
const started=performance.now(), attempts=[];
const groups=[...new Set(records.map(row=>row.id))];
assert.equal(groups.length,6);
async function replay(id) {
    const [owner, depth] = id.split('-');
    const preferred = owner==='parent' && +depth!==72 ? 1 : 0;
    const plan = records.filter(row=>row.id===id).sort((a,b)=>
        (+b.first===4 && +b.second===preferred)-(+a.first===4 && +a.second===preferred) ||
        +b.min_gap_mm-+a.min_gap_mm || +a.first-+b.first || +a.second-+b.second).slice(0,45);
    const saved=states.get(id), name='phase8-bank1-direction-1';
    assert(saved && id.endsWith('-p8-c200'));
    const dir=out+'/'+id;
    writeFileSync(dir+'.witness.tsv',plan.map(r=>[name,200,2,r.first,saved.chosen,saved.file,r.second].join('\t')).join('\n')+'\n',{flag:'wx'});
    const args=[gait,motor,owner==='parent'?parent:candidate,fixture(+depth),dir,'0','--close-shore'];
    let status=0;
    try {await run(binary,args,{cwd:repo,timeout:120000,windowsHide:true});}
    catch(err){assert.equal(err.code,1);assert.equal(err.stderr,'');status=err.code;}
    assert.equal(status,1);
    for (const artifact of ['starts.csv','cases.csv'])
        assert.equal(hash(dir+'/'+artifact),hash(study+'/witnesses-native/'+owner+'-'+depth+'/'+artifact));
    for (const row of csv(dir+'/'+name+'.witness.csv')) attempts.push({id,...row});
}
const pending=[...groups];
await Promise.all(Array.from({length:3},async()=>{while(pending.length)await replay(pending.shift());}));
const columns=Object.keys(attempts[0]);
attempts.sort((a,b)=>a.id.localeCompare(b.id) || +a.action-+b.action || +a.second_action-+b.second_action);
writeFileSync(out+'/attempts.csv',[columns,...attempts.map(r=>columns.map(c=>r[c]))].map(r=>r.join(',')).join('\n')+'\n');
writeFileSync(out+'/summary.json',JSON.stringify({wall_s:(performance.now()-started)/1000,
    baseline_cases:groups.length,recovered:attempts.filter(r=>+r.pass).length,attempted_branches:attempts.length,
    attempted_substeps:attempts.reduce((s,r)=>s+(+r.attempted_substeps),0),binary:hash(binary),
    motor:hash(motor),gait:hash(gait),parent:hash(parent),candidate:hash(candidate),optimizer_updates:0},null,2)+'\n');

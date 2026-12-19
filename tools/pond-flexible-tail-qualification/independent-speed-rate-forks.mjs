import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import {execFile} from 'node:child_process';
import {promisify} from 'node:util';
import {evaluate,fixture,gait,hash,motor,repo} from './shore-boundary-run.mjs';
import {csv} from './publication.mjs';

const run=promisify(execFile);
const seed=0x7512d30b;
const native=path.join(repo,'build/flexible-tail/temperature-v1/native/Release');
const capture=path.join(native,'request_bank_swap_audit.exe'),fork=path.join(native,'request_later_swap.exe');
const evidence=path.join(repo,'assets/research-evidence');
const root=path.join(evidence,'pond-flexible-tail-independent-speed-rate-v1');
const early=path.join(evidence,'pond-flexible-tail-request-early-v1/data');
const actor=path.join(early,'training/actor-1.bin');
const read=f=>JSON.parse(fs.readFileSync(f));
const original=[...read(path.join(early,'bindings.json')).filter(b=>b.file.includes('live_data')),
    ...read(path.join(early,'checkpoint-hashes.json')).filter(b=>path.resolve(repo,b.file)===actor)];
assert(original.some(b=>path.resolve(repo,b.file)===motor) && original.some(b=>path.resolve(repo,b.file)===actor));
const check=()=>original.forEach(b=>assert.equal(hash(path.resolve(repo,b.file)),b.sha256));
const save=(file,data)=>fs.writeFileSync(file,JSON.stringify(data,null,2)+'\n',{flag:'wx'});
check();
fs.mkdirSync(root);
save(path.join(root,'protocol.json'),{seed,depths_mm:[72,75,80],starts:['approach_cw','approach_ccw'],
    cue_s:2.4,request_s:0.8,horizon_from_spawn_s:120,actions:[5,9,10,14],continuation:'greedy',
    protected:original,inputs:[capture,fork,...[72,75,80].map(fixture)].map(f=>({file:path.relative(repo,f),sha256:hash(f)}))});
const began=performance.now(),results=[];
for(const depth of [72,75,80]){
    const dir=path.join(root,String(depth));
    fs.mkdirSync(dir);
    const out=path.join(dir,'baseline');
    fs.writeFileSync(out+'.capture.tsv','approach_cw 120\napproach_ccw 120\n',{flag:'wx'});
    await evaluate(actor,depth,out,'--capture-approaches',seed,30,capture);
    const starts=csv(path.join(out,'starts.csv'));
    assert.equal(starts.length,2);
    for(const name of ['approach_cw','approach_ccw']){
        const start=starts.find(r=>r.case===name);
        assert.equal(+start.depth_mm,depth);
        assert.equal(+start.seed,seed);
        const states=fs.readdirSync(path.join(out,'states')).filter(f=>f.startsWith(name+'-c120-'));
        assert.equal(states.length,1);
        const state=path.join(out,'states',states[0]),stateHash=hash(state);
        const output=path.join(dir,name);
        await run(fork,[gait,motor,actor,state,output,'--captured-speed-rate-forks'],{cwd:repo,windowsHide:true,timeout:20000});
        assert.equal(hash(state),stateHash);
        let entry=null;
        const base=csv(path.join(out,'cases.csv')).find(r=>r.case===name);
        for(const id of [5,9,10,14]){
            const rows=csv(path.join(output,'action-'+id+'.csv')),first=rows[0],second=rows[1],last=rows.at(-1);
            if(entry)assert.deepEqual(first,entry);else entry=first;
            assert.equal(+first.accepted_substeps,1920);
            assert.equal(+second.action,id);
            assert.equal(+second.accepted_substeps,2560);
            assert([0,2].includes(+last.fault));
            if(+last.fault===0)assert.equal(+last.accepted_substeps,96000);
            if(states[0].endsWith('-a'+id+'.bin')){
                assert.equal(+last.accepted_substeps,+base.accepted_substeps);
                assert.equal(+last.fault,+base.fault);
            }
            results.push({depth,name,id,stateHash,entry_mm:+first.shore_gap_mm,minimum_bound_mm:+last.min_bound_mm,
                fault:+last.fault,time_s:+last.accepted_substeps/800,finish:+last.fault===0});
        }
    }
}
check();
assert.equal(new Set(results.map(r=>r.stateHash)).size,6);
assert.equal(results.length,24);
save(path.join(root,'results.json'),{runtime_s:(performance.now()-began)/1000,results});
console.table(results.map(({stateHash,...r})=>r));

import assert from 'node:assert/strict';
import {cpSync,existsSync,mkdirSync,readdirSync,writeFileSync} from 'node:fs';
import path from 'node:path';
import {archive,read,save,study} from './maneuver-selection.mjs';
import {hash,repo,evidence} from './shore-boundary-run.mjs';
import {csv,stallPass} from './publication.mjs';
import {seedPass} from './shore-boundary-publication.mjs';

// Preserve receipts, individual negative outcomes and the 80 mm arc evidence.
// Long macro traces for other starts stay in the immutable local run directory.
const target=path.join(archive,'evaluation');
assert(existsSync(path.join(study,'qualification/decision.json')),'Evaluation still open');
function comparison() {
    const q=path.join(study,'qualification'),decision=read(path.join(q,'decision.json'));
    if(!decision.fixed)return;
    const lines=['suite,depth_mm,seed,case,parent_pass,candidate_pass,parent_seconds,candidate_seconds,parent_min_clearance_mm,candidate_min_clearance_mm,parent_max_stall_controls,candidate_max_stall_controls'];
    function add(suite,mm,seed,where,base) {
        const a=csv(path.join(base,'cases.csv')),b=csv(path.join(where,'cases.csv'));
        assert.deepEqual(a.map(r=>r.case),b.map(r=>r.case));
        const pass=suite==='unseen'?seedPass:r=>r.pass==='1'&&r.fault==='0'&&+r.accepted_substeps===144000&&+r.attempted_substeps===144000&&+r.min_clearance_mm>0&&stallPass(r);
        for(const [i,r] of a.entries()){
            const c=b[i];
            lines.push([suite,mm,seed,r.case,Number(pass(r)),Number(pass(c)),r.simulated_s,c.simulated_s,r.min_clearance_mm,c.min_clearance_mm,r.max_stall_controls,c.max_stall_controls].join(','));
        }
    }
    const seeded=path.join(repo,'assets/research-evidence/pond-flexible-tail-shore-boundary-v1/evaluation/qualification');
    for(const mm of [72,75,80]){
        const name='shore-'+mm;
        add('fixed',mm,'',path.join(q,'candidate',name,'assessment'),path.join(evidence,'qualification/candidate',name,'assessment'));
        for(const seed of [0xB03D2026,0x2C6A2026])
            add('unseen',mm,seed,path.join(q,'seed-'+seed,'candidate','depth-'+mm),path.join(seeded,'seed-'+seed,'parent-128','depth-'+mm));
    }
    assert.equal(lines.length,61);
    writeFileSync(path.join(target,'swimmer-comparison.csv'),lines.join('\n')+'\n',{flag:'wx'});
}
if(process.argv[2]==='--comparison-only'){comparison();process.exit(0);}
mkdirSync(target);
const raw=[];
function copy(folder){
    const source=path.join(study,folder);
    cpSync(source,path.join(target,folder),{recursive:true,errorOnExist:true,filter:file=>{
        const parts=path.relative(study,file).split(path.sep);
        if(parts.includes('installed'))return false;
        if(parts.at(-1)==='traces' && !(parts.includes('shore-80')&&parts.includes('candidate'))) return false;
        return !file.endsWith('.stdout.log') && !file.endsWith('.stderr.log');
    }});
    function visit(dir){
        for(const ent of readdirSync(dir,{withFileTypes:true})){
            const full=path.join(dir,ent.name);
            if(ent.isDirectory())visit(full);
            else raw.push({path:path.relative(study,full).split(path.sep).join('/'),sha256:hash(full)});
        }
    }
    visit(source);
}
for(const folder of ['selection','equivalence-final','qualification','endurance'])
    if(existsSync(path.join(study,folder)))copy(folder);
cpSync(path.join(study,'final-rule-binding.json'),path.join(target,'final-rule-binding.json'));
cpSync(path.join(study,'endurance-rule-binding.json'),path.join(target,'endurance-rule-binding.json'));
save(path.join(target,'local-file-hashes.json'),raw);
comparison();
console.log(JSON.stringify({files:raw.length,update:read(path.join(study,'selection/selected.json')).update}));

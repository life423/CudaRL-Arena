import assert from 'node:assert/strict';
import {mkdirSync,readFileSync,readdirSync,writeFileSync} from 'node:fs';
import path from 'node:path';
import {repo,fixture,gait,motor,parent,hash,evaluate} from '../pond-flexible-tail-qualification/shore-boundary-run.mjs';
import {csv} from '../pond-flexible-tail-qualification/publication.mjs';

const run=path.join(repo,'build/flexible-tail/shore-root-cause-v1');
const evidence=path.join(repo,'assets/research-evidence/pond-flexible-tail-shore-root-cause-v1/unseen');
const prior=path.join(repo,'assets/research-evidence/pond-flexible-tail-maneuver-room-v1');
const archivedParent=path.join(repo,'assets/research-evidence/pond-flexible-tail-shore-boundary-v1/evaluation/qualification');
const candidate=path.join(prior,'training/actor-8.bin');
const exe=path.join(run,'diagnostic-build/Release/shore_decision_capture.exe');
const folder=path.join(run,'unseen');
mkdirSync(folder,{recursive:true}); mkdirSync(evidence,{recursive:true});
const expected=[];
const states=[];
const archivedRuns=[];
const seeds=[2956795942,745152550];
const phases=new Map();
const checked=['case','pass','fault','accepted_substeps','attempted_substeps','min_clearance_mm',
    'max_stall_controls','unique_cells','max_depth_error_mm','max_tilt_deg','close_s','first_exit_s'];
for (const seed of seeds) for(const depth of [72,75,80]) {
    const relative='seed-'+seed;
    for(const [owner,actor] of [['parent',parent],['candidate',candidate]]) {
        const ref=owner==='candidate'?path.join(prior,'evaluation/qualification',relative,'candidate','depth-'+depth):
            path.join(archivedParent,relative,'parent-128','depth-'+depth);
        const rows=csv(path.join(ref,'cases.csv'));
        const starts=csv(path.join(ref,'starts.csv'));
        const key=owner+'-'+seed+'-'+depth;
        const output=path.join(folder,key);
        const plan=[];
        for(const r of rows) {
            if(r.pass==='1') continue;
            // This table contains raw native fails. The two completed swims that
            // exceed the individual publication stall limit are in replay-stalls.mjs.
            const last=Number(r.simulated_s);
            const samples=new Set([40]);
            for(let tick=40;tick*.02 < last;tick+=40) {
                if(tick*.02 >= last-24) samples.add(tick);
            }
            if(last>32) samples.add(40*Math.floor((last-32)/.8));
            for(const tick of samples) {
                plan.push(r.case+'\t'+tick);
                phases.set(key+'/'+r.case,starts.find(s=>s.case===r.case).phase);
            }
        }
        // Repeat all six original fixtures to verify the full raw score table.
        writeFileSync(output+'.capture.tsv',plan.join('\n')+'\n',{flag:'wx'});
        await evaluate(actor,depth,output,'--seeded-bank',seed,120,exe);
        const replay=csv(path.join(output,'cases.csv'));
        assert.deepEqual(csv(path.join(output,'starts.csv')),starts);
        assert.deepEqual(replay.map(r=>checked.map(k=>r[k])),rows.map(r=>checked.map(k=>r[k])));
        const files=readdirSync(path.join(output,'states')).sort();
        const found=[];
        for(const file of files) {
            const m=/^(.+)-c(\d+)-a(\d+)\.bin$/.exec(file); if(!m)continue;
            const [,name,control,action]=m;
            const id=key+'-'+name+'-c'+control;
            const filename=path.relative(repo,path.join(output,'states',file)).replaceAll('\\','/');
            states.push([id,owner,depth,phases.get(key+'/'+name),control,action,filename]);
            found.push(name+'\t'+control);
        }
        assert.deepEqual(found.sort(),plan.slice().sort());
        for(const r of replay) expected.push([key,r.case,r.pass,r.fault,r.simulated_s,r.min_clearance_mm,
            r.max_stall_controls,r.unique_cells,r.close_s]);
        archivedRuns.push({owner,seed,depth,actor_sha256:hash(actor),fixtures_sha256:hash(fixture(depth)),
            gait_sha256:hash(gait),motor_sha256:hash(motor),reproduced_swims:rows.length,
            cases_sha256:hash(path.join(output,'cases.csv')),capture_count:found.length});
    }
}
writeFileSync(path.join(folder,'states.tsv'),['id\towner\tdepth_mm\tphase\tcontrol\tchosen\tfile',...states.map(r=>r.join('\t'))].join('\n')+'\n');
writeFileSync(path.join(evidence,'reproduced.csv'),['replay,case,pass,fault,simulated_s,min_clearance_mm,max_stall_controls,unique_cells,close_s',...expected.map(r=>r.join(','))].join('\n')+'\n');
writeFileSync(path.join(evidence,'capture.json'),JSON.stringify({executable_sha256:hash(exe),decision_count:states.length,groups:archivedRuns},null,2));
console.log('Reproduced',expected.length,'archived swimmer outcomes. Saved',states.length,'decision states.');

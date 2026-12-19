import assert from 'node:assert/strict';
import {mkdirSync,readdirSync,readFileSync,writeFileSync} from 'node:fs';
import path from 'node:path';
import {repo,parent,evaluate} from '../pond-flexible-tail-qualification/shore-boundary-run.mjs';
import {csv} from '../pond-flexible-tail-qualification/publication.mjs';
const run=path.join(repo,'build/flexible-tail/shore-root-cause-v1'), dir=path.join(run,'stalls');
mkdirSync(dir,{recursive:true});
const manifest=['id\towner\tdepth_mm\tphase\tcontrol\tchosen\tfile'];
const events=[];
for(const [seed,depth,expected] of [[2956795942,80,419],[745152550,75,426]]){
    const name='approach_cw',caseId='parent-'+seed+'-'+depth,out=path.join(dir,caseId);
    const all=Array.from({length:224},(_,j)=>(j+1)*40);
    writeFileSync(out+'.capture.tsv',all.map(c=>name+'\t'+c).join('\n')+'\n',{flag:'wx'});
    await evaluate(parent,depth,out,'--seeded-bank',seed,120,path.join(run,'diagnostic-build/Release/shore_decision_capture.exe'));
    const result=csv(path.join(out,'cases.csv')).find(r=>r.case===name);
    assert.equal(+result.max_stall_controls,expected);assert.equal(+result.fault,0);
    const phase=csv(path.join(out,'starts.csv')).find(r=>r.case===name).phase;
    const crossings=readFileSync(path.join(out,'states',name+'-stall-crossings.csv'),'utf8').trim().split(/\r?\n/).map(s=>+s.split(',')[0]);
    const selected=new Set();
    for(const c of crossings){
        const firstSlow=c-407;
        events.push({case_id:caseId,case:name,first_slow_s:firstSlow*.02,first_disqualified_s:c*.02,max_stall_s:expected*.02});
        for(const k of all)if(k>=firstSlow-120 && k<c)selected.add(k);
    }
    const snapshots=readdirSync(path.join(out,'states'));
    for(const k of selected){
        const file=snapshots.find(s=>s.startsWith(name+'-c'+k+'-a')&&s.endsWith('.bin'));assert(file);
        const action=Number(file.split('-a').pop().split('.')[0]);
        manifest.push([caseId+'-'+name+'-c'+k,'parent',depth,phase,k,action,path.relative(repo,path.join(out,'states',file)).replaceAll('\\','/')].join('\t'));
    }
}
writeFileSync(path.join(dir,'states.tsv'),manifest.join('\n')+'\n');
writeFileSync(path.join(dir,'crossings.json'),JSON.stringify(events,null,2)+'\n');
console.log(manifest.length-1,'decision states for',events.length,'stall-limit crossings');

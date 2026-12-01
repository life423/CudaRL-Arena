import assert from 'node:assert/strict';
import path from 'node:path';
import {mkdirSync,writeFileSync,readFileSync} from 'node:fs';
import {repo,hash} from './shore-boundary-run.mjs';
import {csv} from './publication.mjs';

const old=path.join(repo,'assets/research-evidence/pond-flexible-tail-request-selection-v1/data');
for(const f of JSON.parse(readFileSync(path.join(old,'bindings.json'))))assert.equal(hash(path.resolve(repo,f.file)),f.sha256);
const source=csv(path.join(old,'training/request-decisions-1.csv'));
const out=path.join(repo,'assets/research-evidence/pond-flexible-tail-request-diagnostic-v1');
mkdirSync(out,{recursive:true});
const selected=[],used=new Set();
for(const depth of [72,75,80])for(const sign of [-1,1])for(const kind of ['keep','straight','reverse']){
    const target=5+5*(([72,75,80].indexOf(depth)+['keep','straight','reverse'].indexOf(kind)+(sign>0?1:0))%3);
    const candidates=source.filter(r=>{
        const slot=+r.slot,lane=+r.lane,a=+r.action;
        if(slot<1||+r.turn_before!==sign||+r.depth_mm!==depth||used.has(lane)||
            +r.gap_mm<=0||+r.gap_mm>20||r.forecast_room!=='1')return false;
        const prior=+source[(slot-1)*1024+lane].action,rate=prior%5-2;
        if(Math.sign(rate)!==sign||Math.floor(prior/5)!==Math.floor(a/5))return false;
        return a%5-2===(kind==='keep'?rate:kind==='reverse'?-rate:0);
    }).sort((a,b)=>Math.abs(+a.gap_mm-target)-Math.abs(+b.gap_mm-target)||+a.lane-+b.lane);
    assert(candidates.length,depth+' '+sign+' '+kind);
    const r=candidates[0];used.add(+r.lane);selected.push(r.slot+' '+r.lane+' '+r.action);
}
writeFileSync(path.join(out,'states.txt'),selected.join('\n')+'\n',{flag:'wx'});

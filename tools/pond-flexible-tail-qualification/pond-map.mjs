// Rebuild the standalone maps from the two native endurance runs. The east test stays separate.
import fs from 'node:fs';
import path from 'node:path';
import assert from 'node:assert/strict';
import {repo,hash} from './shore-boundary-run.mjs';
import {continuousPass,csv} from './publication.mjs';
const root=path.join(repo,'assets/research-evidence');
const dir=path.join(root,'pond-flexible-tail-pond-map-v1');
const original=path.join(root,'pond-flexible-tail-appended-coverage-v3/data/continuous/update-016/assessment');
const file=(...parts)=>path.join(dir,...parts);
const read=(...parts)=>JSON.parse(fs.readFileSync(file(...parts),'utf8'));
const habitat=JSON.parse(fs.readFileSync(path.join(repo,'flexible-tail-preview/habitat.json'),'utf8'));
const sides=['godot','split'],names=['godot_rest','northeast','west','southwest'].map(n=>'endurance_'+n);
const grid=csv(file('split/coverage.csv')).map(r=>[Math.round(20*r.x_m),Math.round(20*r.z_m)]);
const keys=grid.map(c=>c.join(','));
const key=r=>[r.x_index,r.z_index].join(',');
assert.equal(new Set(keys).size,345);
const points=csv(file('pose-check.csv'));
const fit=[72,75,80].map(mm=>{
    const rows=points.filter(r=>+r.depth_mm===mm);
    assert.deepEqual(rows.map(key),keys);
    return {mm,positive:rows.filter(r=>+r.local_yaws>0).length,allEight:rows.filter(r=>+r.local_yaws===8).length,
        minBest:Math.min(...rows.map(r=>+r.best_bound_mm))};
});
const flat=(x,z)=>Math.hypot(x/habitat.flat_radius_x_m,z/habitat.flat_radius_z_m)<=1;
const zones=grid.map(([x,z])=>flat(x*.05,z*.05)?'flat':(z<0?'north':'south')+(x<0?'west':'east'));
const count=(rows,fn)=>rows.reduce((s,r,i)=>s+Number(fn(r,i)),0);
const baseStart=[];
let eastOriginal;
const analysis={fit},display={grid,habitat};
for(const id of sides){
    const cases=csv(file(id,'cases.csv')),visits=csv(file(id,'cell-visits.csv')),cover=csv(file(id,'coverage.csv'));
    const report=read(id,'summary.json'),receipt=read(id+'.receipt.json');
    assert.deepEqual(cases.map(r=>r.case),names);
    assert.deepEqual([report.cases,report.horizon_s,report.resets,report.optimizer_updates],[4,1800,0,0]);
    assert.deepEqual([receipt.exit,receipt.signal],[report.pass?0:1,null]);
    assert.deepEqual(cover.map(r=>[Math.round(20*r.x_m),Math.round(20*r.z_m)]),grid);
    const credited=grid.map((_,j)=>names.filter(k=>+cover[j][k]).length);
    const touched=grid.map(()=>0);
    const swims=[];
    display[id]=[];
    for(const [i,r] of cases.entries()){
        const k=r.case;
        assert(continuousPass(r),k);
        const rows=visits.filter(x=>x.case===k);
        const detail=new Map(rows.map(v=>[key(v),v]));
        assert.equal(detail.size,rows.length);
        assert(rows.every(x=>+x.in_reference===1 && keys.includes(key(x))));
        const times=keys.map((cell,j)=>{
            const v=detail.get(cell);
            if(v)touched[j]++;
            const qualifies=!!v&&+v.first_credit_control>=0;
            assert.equal(qualifies,!!+cover[j][k]);
            if(v&&!qualifies)assert(+v.longest_stay_controls<50);
            return v?[+v.first_entry_control,+v.first_credit_control]:[-1,-1];
        });
        const tr='traces/'+k+'.csv';
        if(id==='godot')assert.equal(hash(file(id,tr)),hash(path.join(original,tr)));
        const rowsTrace=csv(file(id,tr)),initial=rowsTrace[0];
        const start=['x_m','y_m','z_m','heading_x','heading_z','actual_COM_speed_mm_s'].map(x=>initial[x]);
        if(id==='godot')baseStart.push(start);else assert.deepEqual(start,baseStart[i]);
        const run=rowsTrace.filter(x=>x.event==='macro');
        assert.equal(run.length,22500);
        assert(run.every((x,j)=>+x.control===4*(j+1)));
        const requests=rowsTrace.filter(x=>x.event==='decision'),bins=Array(15).fill(0);
        assert.equal(requests.length,2249);
        let streak=0,longest=0;
        for(const [j,q] of requests.entries()){
            assert.equal(+q.control,(j+1)*40);
            const scores=Array.from({length:15},(_,a)=>+q['logit'+a]);
            assert.equal(+q.action,scores.indexOf(Math.max(...scores)));
            bins[+q.action]++;
            streak=(+q.action%5)<2?streak+1:0;
            longest=Math.max(longest,streak);
        }
        if(id==='split'&&!i)eastOriginal=rowsTrace;
        const scored=times.filter(t=>t[1]>=0).length;
        assert.equal(scored,+r.unique_cells);
        const depth=Math.round(-1000*initial.y_m);
        const moving=[initial,...run].map(a=>[Math.round(a.x_m*1e5),Math.round(a.z_m*1e5)]);
        const cumulative=Array.from({length:6},(_,j)=>count(times,t=>t[1]>=0&&t[1]<=(j+1)*15000));
        const summary={name:k,depth,scored,entered:rows.length,brief:rows.length-scored,never:345-rows.length,
            speed_mm_s:+r.mean_speed_mm_s,stall_s:+r.max_stall_controls/50,min_bound_mm:+r.min_clearance_mm,
            cumulative_5min:cumulative,requests:bins,straight:+r.keep,left:+r.left,right:+r.right,
            longest_right_s:longest*.8,flat_samples:count(run,q=>flat(q.x_m,q.z_m)),
            band_samples:count(run,q=>+q.clearance_bound_mm<=20),samples:run.length};
        swims.push(summary);
        // 0.4 s display samples. Cell visit times remain at the 20 ms control resolution.
        display[id].push({points:moving.filter((_,j)=>j%5===0).flat(),times,depth});
    }
    const union=count(credited,v=>v>0),miss=count(touched,v=>v===0);
    assert.equal(union,report.union_cells);
    const sum=k=>swims.reduce((s,x)=>s+x[k],0);
    const zonesSummary={};
    for(const z of new Set(zones)){
        const indices=zones.map((v,i)=>v===z?i:-1).filter(i=>i>=0);
        zonesSummary[z]={scored:count(indices,j=>credited[j]>0),total:indices.length};
    }
    const total=sum('straight')+sum('left')+sum('right');
    analysis[id]={swims,union,never:miss,brief:345-union-miss,allFour:count(credited,n=>n===4),
        mean_coverage:sum('scored')/4/345,mean_speed_mm_s:sum('speed_mm_s')/4,
        decisions:total,straight:sum('straight'),left:sum('left'),right:sum('right'),
        speed12:swims.reduce((v,s)=>v+s.requests.slice(10).reduce((a,b)=>a+b),0),
        fraction_above_flat_bed:sum('flat_samples')/sum('samples'),band_samples:sum('band_samples'),
        zones:zonesSummary,wall_s:report.wall_s};
}
const branch=csv(file('east-test/endurance_godot_rest.csv'));
const first=branch.findIndex((r,i)=>r.action!==eastOriginal[i].action);
assert(first>0);
assert.deepEqual(branch.slice(0,first),eastOriginal.slice(0,first));
assert.deepEqual([+branch[first].time_s,+eastOriginal[first].action,+branch[first].action],[742.4,10,12]);
assert.equal(fs.readFileSync(file('east-test/request.txt'),'utf8').trim(),'endurance_godot_rest 37120 10 12');
for(const k of ['x_m','z_m','y_m','heading_x','heading_z','actual_COM_speed_mm_s','clearance_bound_mm'])
    assert.equal(branch[first][k],eastOriginal[first][k]);
const eastern=grid.filter(([x])=>x>=11);
const edge=Math.min(...eastern.map(([x])=>x*50-25));
display.east=[];
analysis.east={decision_s:742.4,boundary_mm:edge,east_cells:eastern.length,results:[]};
for(const [i,id] of ['split','east-test'].entries()){
    const r=csv(file(id,'cases.csv'))[0];
    assert(continuousPass(r));
    const selected=(i?branch:eastOriginal).filter(s=>s.time_s>=742.4&&s.time_s<=762.4&&s.event==='macro');
    const best=selected.reduce((a,b)=>+a.x_m>+b.x_m?a:b);
    const hits=csv(file(id,'cell-visits.csv')).filter(v=>v.case===names[0]&&v.x_index>=11&&v.first_credit_control>=0);
    display.east.push(selected.map(s=>[+s.x_m*1000,+s.z_m*1000]));
    analysis.east.results.push({id,max_x_mm:1000*best.x_m,time_s:+best.time_s,scored:+r.unique_cells,
        min_bound_mm:+r.min_clearance_mm,credits_east_s:hits.map(h=>h.first_credit_control/50)});
}
const eastVisits=csv(file('split/cell-visits.csv')).filter(v=>v.x_index>=11 || v.z_index<=-8);
assert.equal(eastVisits.length,0);
const missed=['x_center_mm,z_center_mm,region,split_2,godot_appended_16,clear_yaws_72mm,clear_yaws_75mm,clear_yaws_80mm'];
for(const [j,[x,z]] of grid.entries()){
    const status=id=>{
        const t=display[id].map(s=>s.times[j]);
        return t.some(pair=>pair[1]>=0)?'visited':t.some(pair=>pair[0]>=0)?'brief':'never';
    };
    if(status('split')==='visited')continue;
    const poses=points.filter(r=>key(r)===keys[j]).sort((a,b)=>a.depth_mm-b.depth_mm);
    missed.push([50*x,50*z,zones[j],status('split'),status('godot'),...poses.map(r=>r.local_yaws)].join(','));
}
assert.equal(missed.length,1+keys.length-analysis.split.union);
fs.writeFileSync(file('missed-cells.csv'),missed.join('\n')+'\n');
display.analysis=analysis;
fs.writeFileSync(file('findings.json'),JSON.stringify(analysis,null,2)+'\n');
for(const id of sides)console.log(id,JSON.stringify({...analysis[id],swims:undefined}));
console.log('East replay',JSON.stringify(analysis.east));
const template=fs.readFileSync(new URL('./pond-map.template.html',import.meta.url),'utf8');
fs.writeFileSync(file('pond-map.html'),template.replace('__POND_DATA__',JSON.stringify(display)));

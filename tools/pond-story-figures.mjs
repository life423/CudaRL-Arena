// node tools/pond-story-figures.mjs <whole-pond-runs> <food-runs> [--write]
// Draws the two route figures for the case study and checks its test figures against saved runs.
import {readFileSync,writeFileSync,existsSync} from 'node:fs';
import {join} from 'node:path';
import assert from 'node:assert/strict';

const [swim,food,mode]=process.argv.slice(2);
const read=f=>readFileSync(f,'utf8').trim().split(/\r?\n/);
function cases(...names) {
  return names.flatMap(name=>{
    const [head,...lines]=read(join(swim,name,'cases.csv'));
    const keys=head.split(',');
    return lines.map(l=>Object.fromEntries(l.split(',').map((v,i)=>[keys[i],v])));
  });
}
const hours=r=>r.reduce((s,x)=>s+Number(x.simulated_s),0)/3600;
const stops=r=>r.filter(x=>x.fault!=='0').length;
const mean=(r,key)=>r.reduce((s,x)=>s+x[key]*x.simulated_s,0)/r.reduce((s,x)=>s+Number(x.simulated_s),0);
const near=(a,b,within)=>assert(Math.abs(a-b)<=within,a+' is not '+b);

// Three crossing swimmers, the edge circler and the mirrored swimmer.
const crossing=cases('day-m4-2120','day-m5-2410','day-m6-2910');
near(hours(crossing),135.1,.06); assert.equal(stops(crossing),11);
near(mean(cases('day-m6-2910'),'straight_path_share'),.17,.005);
const edge=cases('day-m11-1620');
near(hours(edge),384,.01); assert.equal(stops(edge),0);
near(mean(edge,'straight_path_share'),.29,.005);
near(mean(cases('day-m1-1150'),'local_coverage'),.98,.005);
near(mean(cases('day-m1-1150'),'straight_path_share'),.51,.005);
near(mean(cases('day-cp4-actor-4940.bin'),'straight_path_share'),.21,.005);
// The release swimmer, as described on the AI page.
const release=cases('day-cp2-actor-3320.bin','day-cp2-3320-s8');
assert.equal(release.length,32); near(hours(release),693.2,.06); assert.equal(stops(release),6);
near(mean(release,'straight_path_share'),.58,.005); near(mean(release,'local_coverage'),.93,.005);

// 140 replays per group, restarted before seven real stops.
const saved=Array(8).fill(0), tried=Array(8).fill(0);
for(const line of read(join(swim,'branch64-m9-1430.log')).filter(l=>l.startsWith('branch ')))
  for(const [,s,n,all] of line.matchAll(/from (\d+) s (\d+)\/(\d+)/g)) {saved[Math.floor(s/8)]+=+n; tried[Math.floor(s/8)]+=+all;}
assert(tried.every(n=>n===140));
assert.deepEqual(saved,[0,0,9,59,104,119,118,128]);
assert.deepEqual(saved.slice(1).map(n=>Math.round(n/1.4)+'%'),
  [...readFileSync('website/dist/case-study.html','utf8').matchAll(/seconds<\/span>.*?<strong>(\d+%)/g)].map(m=>m[1]));

// Matching 15-round food tests, before and after learned caution.
const test=name=>{
  const log=read(join(food,'eval-'+name+'.log')).filter(l=>l.startsWith('round '));
  assert.equal(log.length,15);
  const sum=re=>log.reduce((s,l)=>s+Number(l.match(re)[1]),0);
  return [sum(/\| stops (\d+)/),sum(/ eaten (\d+)/)];
};
assert.deepEqual(test('cp2a'),[13,92]); assert.deepEqual(test('con3'),[1,138]);

// The same hour from the same start for both swimmers. Pond shape from draw-hour.js.
const scale=190, cx=180, cy=126, n1=v=>Math.round(v*10)/10;
const xy=(x,z)=>n1(cx+x*scale)+','+n1(cy+z*scale);
const shore=Array.from({length:120},(_,i)=>{
  const a=2*Math.PI*i/120, e=1+.022*Math.sin(a*3+.8)+.014*Math.cos(a*5-.4)+.009*Math.sin(a*7);
  return xy(.88*e*Math.cos(a),.60*e*Math.sin(a));
}).join(' ');
for(const [name,run,title] of [
  ['edge-hour','day-m11-1620','One hour of the swimmer that circled the edge'],
  ['open-hour','day-cp2-3320-s8','The same hour for the swimmer in the app, crossing the middle']]) {
  const rows=read(join(swim,run,'traces/endurance_southwest.csv')).slice(1).map(l=>l.split(',').map(Number))
    .filter(r=>r[0]>=6*3600 && r[0]<=7*3600);
  assert.equal(rows.length,4501);
  const path=rows.filter((_,i)=>i%3===0).map(r=>xy(r[1],r[3])).join(' ');
  const svg=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 360 252" fill="none" stroke-linejoin="round" stroke-linecap="round">',
    '<title>'+title+'</title>','<rect width="360" height="252" fill="#102f2a"/>',
    '<polygon points="'+shore+'" fill="#1c4a40" stroke="#bce6c8" stroke-width="1.5"/>',
    '<polyline points="'+path+'" stroke="#ffd18d" stroke-width=".9"/>','</svg>',''].join('\n');
  const out='website/dist/assets/'+name+'.svg';
  if(mode==='--write')writeFileSync(out,svg);
  else {assert(existsSync(out)); assert.equal(readFileSync(out,'utf8').replaceAll('\r\n','\n'),svg,out);}
  console.log(name,svg.length);
}
console.log('Case study figures match the saved runs.');

// Offline sensitivity check. Only scratch copies in the study folder are
// modified. Removing the 16 column weights zeros the contribution of input 17.
import fs from 'node:fs';
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {spawnSync} from 'node:child_process';
const build='build/flexible-tail/motor-speed-error-v1/verified-continuation';
const root=build+'/study', out=root+'/feedback-probe';
const read=f=>JSON.parse(fs.readFileSync(f,'utf8'));
const hash=file=>createHash('sha256').update(fs.readFileSync(file)).digest('hex');
const verify=(file,digest)=>assert.equal(hash(file),digest.toLowerCase());
const surge=read(root+'/surge/receipt.json'),grid=read(root+'/grid-16.json');
const exe=build+'/turn-speed-surge.exe';
function check(){
  for(const p of read(root+'/protected.json'))verify(p.Path,p.Hash);
  for(const p of surge.inputs)verify(p.file,p.sha256);
  verify(exe,surge.executable);verify(grid.exe,grid.exeHash);
  for(const u of [13,16])verify(root+'/training/actor-'+u+'.bin',read(root+'/grid-'+u+'.json').actor);
}
check();
fs.mkdirSync(out);
const ids=[],links=[];
for(const u of [13,16]){
  const file=root+'/training/actor-'+u+'.bin';
  for(const muted of [false,true]){
    const id=16+u+(muted?100:0);
    const b=fs.readFileSync(file);
    assert.equal(b.length,2724);assert.equal(b.readUInt32LE(28),4);
    assert.equal(b.readUInt32LE(36),3);assert.equal(b.readUInt32LE(48),7);
    for(let j=0;j<3;j++)assert.equal(b.readFloatLE(80+4*(31*j+17)),0);
    if(muted){
      for(let j=0;j<16;j++)b.writeFloatLE(0,472+4*(31*j+17));
      let h=14695981039346656037n;
      for(const byte of b.subarray(24))h=BigInt.asUintN(64,(h^BigInt(byte))*1099511628211n);
      b.writeBigUInt64LE(h,16);
    }
    const scratch=out+'/actor-'+id+'.bin';
    fs.writeFileSync(scratch,b,{flag:'wx'});
    ids.push(id);
    links.push({id,update:16+u,muted,source:hash(file),scratch:hash(scratch)});
  }
}
function run(executable,args){
  const t=performance.now();
  const p=spawnSync(executable,args.map(String),{timeout:20000,windowsHide:true,encoding:'utf8'});
  const record={executable,args,exit:p.status,seconds:(performance.now()-t)/1000,stderr:p.stderr};
  fs.appendFileSync(out+'/processes.jsonl',JSON.stringify(record)+'\n');
  assert.equal(p.status,0,p.error?.message??p.stderr);
}
run(exe,[...surge.inputs.slice(1,5).map(p=>p.file),out+'/incident',out,...ids]);
const rows=['update,feedback,speed_at_1510p4,elapsed_s,fault,grid_mae,grid_motion,grid_combined'];
for(const {id,update,muted} of links){
  const target=out+'/grid-'+id+'.csv';
  run(grid.exe,[grid.args[0],out+'/actor-'+id+'.bin',grid.args[2],target]);
  if(!muted)assert.equal(hash(target),hash(root+'/grid-'+(update-16)+'.csv'));
  const [incident]=fs.readFileSync(out+'/incident/surge-'+id+'.csv','utf8').trim().split(/\r?\n/).slice(1);
  if(id===32)assert.equal(incident.split(',').slice(1).join(','),fs.readFileSync(root+'/surge/surge-16.csv','utf8').split(/\r?\n/)[1].split(',').slice(1).join(','));
  const fields=incident.split(',');
  const g=fs.readFileSync(target,'utf8').trim().split(/\r?\n/).slice(1).map(t=>t.split(',').map(Number));
  assert(g.length===36&&g.every(a=>a[10]===25&&a[15]>0&&!a[16]));
  rows.push([update,muted?'muted':'active',fields[5],fields[7],fields[8],g.reduce((a,b)=>a+b[7],0)/36,
    g.filter(a=>a[12]).length,g.filter(a=>a[12]&&a[7]<=a[1]*.20).length].join(','));
}
check();
fs.writeFileSync(out+'/probe.json',JSON.stringify({optimizer_steps:0,links},null,2)+'\n',{flag:'wx'});
fs.writeFileSync(out+'/probe.csv',rows.join('\n')+'\n',{flag:'wx'});
console.log(rows.join('\n'));

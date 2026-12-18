import {spawnSync} from 'node:child_process';
import fs from 'node:fs';
import {createHash} from 'node:crypto';
const root=(process.argv[2]??'build/flexible-tail/turn-speed-v1')+'/study';
const read=path=>JSON.parse(fs.readFileSync(path,'utf8'));
const pins=read(root+'/protected.json');
function check(){
 for(const pin of pins)if(createHash('sha256').update(fs.readFileSync(pin.Path)).digest('hex').toUpperCase()!==pin.Hash)throw Error('Input mismatch: '+pin.Path);
}
check();
const ref=read(root+'/skills-0.json');
const last=read(root+'/training/result.json').updates_completed;
for(let u=1;u<last;u++){
 if(process.argv.length>3&&!process.argv.slice(3).map(Number).includes(u))continue;
 if(fs.existsSync(root+'/skills-'+u+'.json'))continue;
 const args=[...ref.arguments];
 if(read(root+'/training/result.json').study==='speed-error')args[7]='speed-error';
 args[2]=root+'/training/actor-'+u+'.bin';
 args[5]=root+'/eval-'+u;
 if(fs.existsSync(args[5]))throw Error('Existing assessment');
 const start=performance.now();
 const proc=spawnSync(ref.executable,args,{windowsHide:true,encoding:'utf8',timeout:20000});
 const receipt={executable:ref.executable,arguments:args,exit:proc.status,wall_s:(performance.now()-start)/1000,timeout:proc.error?.code==='ETIMEDOUT',stdout:proc.stdout,stderr:proc.stderr};
 fs.writeFileSync(root+'/skills-'+u+'.json',JSON.stringify(receipt,null,2),{flag:'wx'});
 if(proc.status!==0)throw Error(JSON.stringify(receipt));
 const a=read(args[5]+'/result.json');
 if(a.global_faults||a.optimizer_updates)throw Error('Invalid evaluation');
 console.log(u,a.candidate_straight_retention,a.candidate_main_15_passes,a.candidate_main_30_passes);
}
check();

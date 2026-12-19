import {spawnSync} from 'node:child_process';
import fs from 'node:fs';
import {createHash} from 'node:crypto';
const base=process.argv[2]??'build/flexible-tail/turn-speed-v1';
const root=base+'/study';
const ref=JSON.parse(fs.readFileSync(root+'/skills-0.json','utf8'));
const transfer=process.argv[3];
const exe=transfer||base+'/native/Release/turn_speed_grid.exe';
const prefix=transfer?'transfer-':'grid-';
const hash=file=>createHash('sha256').update(fs.readFileSync(file)).digest('hex');
const last=JSON.parse(fs.readFileSync(root+'/training/result.json')).updates_completed;
for(let u=0;u<=last;++u){
 const model=root+'/training/actor-'+u+'.bin';
 const args=[ref.arguments[0],model,ref.arguments[3],root+'/'+prefix+u+'.csv'];
 const receipt=root+'/'+prefix+u+'.json';
 if(fs.existsSync(receipt))continue;
 const t=performance.now();
 const p=spawnSync(exe,args,{timeout:20000,windowsHide:true,encoding:'utf8'});
 const log={exe,exeHash:hash(exe),actor:hash(model),args,exit:p.status,seconds:(performance.now()-t)*.001,stderr:p.stderr};
 fs.writeFileSync(receipt,JSON.stringify(log,null,2),{flag:'wx'});
 console.log(u,log.seconds,p.status);
 if(p.status!==0)throw Error(p.stderr);
}

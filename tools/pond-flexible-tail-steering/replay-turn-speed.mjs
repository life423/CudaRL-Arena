import {spawnSync} from 'node:child_process';
import fs from 'node:fs';
import {createHash} from 'node:crypto';
const base=process.argv[2]??'build/flexible-tail/turn-speed-v1';
const root=base+'/study';
const ref=JSON.parse(fs.readFileSync(root+'/train-8.json','utf8'));
const exe=base+'/native/Release/turn_speed_replay.exe';
const hash=file=>createHash('sha256').update(fs.readFileSync(file)).digest('hex');
const last=JSON.parse(fs.readFileSync(root+'/training/result.json')).updates_completed;
const first=Number(process.argv[3]??1),prefix=process.argv[4]??'exposure';
if(!Number.isInteger(first)||first<1||first>last||(first-1)%8||!/^[a-z0-9-]+$/.test(prefix))throw Error('Bad replay range or prefix');
for(let u=first;u<=last;u+=8){
 const end=Math.min(last,u+7);
 const args=[...ref.arguments.slice(1,4),root+'/training/checkpoints',String(u),String(end),root+'/'+prefix+'-'+end+'.csv'];
 const receipt=root+'/'+prefix+'-'+end+'.json';
 if(fs.existsSync(receipt))throw Error('Existing exposure study');
 const t=performance.now();
 const p=spawnSync(exe,args,{timeout:20000,windowsHide:true,encoding:'utf8'});
 const log={exe,exeHash:hash(exe),args,exit:p.status,seconds:(performance.now()-t)*.001,stderr:p.stderr,stdout:p.stdout};
 fs.writeFileSync(receipt,JSON.stringify(log,null,2),{flag:'wx'});
 console.log(u,log.seconds,p.status,p.stdout);
 if(p.status!==0)throw Error(p.stderr);
}

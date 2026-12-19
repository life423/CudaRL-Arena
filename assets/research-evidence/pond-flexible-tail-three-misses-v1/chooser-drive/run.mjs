import fs from 'node:fs';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {execFileSync} from 'node:child_process';
import {createHash} from 'node:crypto';
const dir=path.dirname(fileURLToPath(import.meta.url)),old=path.resolve(dir,'..');
const records=fs.readFileSync(old+'/commands.jsonl','utf8').trim().split('\n').map(JSON.parse.bind(JSON));
// The handoff is one chooser interval before the last demonstrated 24 s moving escape.
const cases=[['fresh-80-parallel-ccw-t1-s0',4,1,19],['fresh-72-departure-ccw-t1-s2',11,0,21],['fresh-80-departure-ccw-t1-s0',1,0,20]];
function verify(){for(const p of JSON.parse(fs.readFileSync(old+'/bindings.json')).inputs)
 if(createHash('sha256').update(fs.readFileSync(p.file)).digest('hex').toUpperCase()!==p.sha256)throw Error(p.file);}
verify();
for(const [key,a,p,index] of cases){
 if(process.argv[2]&&key!==process.argv[2])continue;
 const replace=process.argv[3]??'-1',action=process.argv[4]??'-1';
 const name=replace==='-1'?key:key+'-replace-'+replace+'-with-'+action;
 const sub=path.join(dir,name);if(fs.existsSync(sub+'/receipt.json'))continue;
 const record=records.find(x=>x.id===key&&!x.error);
 const args=[...record.args];args[4]=sub;
 const env={ACTION:String(a),PULSE:String(p),INDEX:String(index),REPLACE_AT:replace,REPLACEMENT:action};
 const exe=path.join(dir,'build/drive.exe'); const start=performance.now();
 execFileSync(exe,args,{env:{...process.env,...env},timeout:20000,windowsHide:true,encoding:'utf8'});
 fs.writeFileSync(sub+'/receipt.json',JSON.stringify({exe,args,env,timeout_ms:20000,elapsed_s:(performance.now()-start)/1000},null,2));
 const rows=fs.readFileSync(sub+'/actions.csv','utf8').trim().split('\n');
 console.log(name,rows.length-1,rows.at(-1));
}
verify();

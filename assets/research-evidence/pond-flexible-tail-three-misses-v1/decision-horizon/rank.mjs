import fs from 'node:fs';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {execFile} from 'node:child_process';
import {promisify} from 'node:util';
import {createHash} from 'node:crypto';
const dir=path.dirname(fileURLToPath(import.meta.url)),old=path.resolve(dir,'..'),run=promisify(execFile);
const inputs=JSON.parse(fs.readFileSync(old+'/bindings.json')).inputs;
function verify(){for(const p of inputs)if(createHash('sha256').update(fs.readFileSync(p.file)).digest('hex').toUpperCase()!==p.sha256)throw Error(p.file);}
verify();
const receipts=fs.readFileSync(old+'/commands.jsonl','utf8').trim().split('\n').map(x=>JSON.parse(x));
const cases=[['fresh-72-departure-ccw-t1-s2',11,0,18870],['fresh-80-departure-ccw-t1-s0',1,0,18873],['fresh-80-parallel-ccw-t1-s0',4,1,18313]];
async function batch(c,mode,i=0){
 const [key,a,p,step]=c,sub=path.join(dir,mode,key+(mode==='fork'?'-'+i:''));
 const rec=sub+'/receipt.json';
 if(fs.existsSync(rec))return JSON.parse(fs.readFileSync(rec)).stdout;
 const args=[...receipts.find(x=>x.id===key&&!x.error).args];args[4]=sub;
 const exe=path.join(dir,'build/rank.exe');
 const env={MODE:mode,ACTION:String(a),PULSE:String(p),STOP_STEP:String(step),INDEX:String(i)};
 const start=performance.now();const {stdout}=await run(exe,args,{env:{...process.env,...env},timeout:20000,windowsHide:true});
 fs.writeFileSync(rec,JSON.stringify({exe,args,env,timeout_ms:20000,elapsed_s:(performance.now()-start)/1000,stdout},null,2));return stdout;
}
const stage=process.argv[2];
if(stage==='rank'){await Promise.all(cases.map((c,i)=>batch(c,'rank',[22,21,20][i])));}else if(stage==='distance'){
 await Promise.all(cases.map(async c=>{
  await batch(c,'prefix');
  for(let i=Math.floor((c[3]-1)/640);i>=0;--i){
   const res=await batch(c,'fork',i);
   if(Number(res.match(/safe_moving=(\d+)/)[1])>0)break;
  }
 }));
}else if(stage==='grid')await Promise.all(cases.map(c=>batch(c,'grid')));
else if(stage==='causal'){
 const groups=receipts.filter(x=>x.id.endsWith('-t1-s0'));let idx=0;
 async function worker(){while(idx<groups.length)await batch([groups[idx++].id,0,0,0],'causal');}
 await Promise.all(Array.from({length:4},worker));
}else throw Error('Select distance, grid or causal');
verify();console.log(stage+' complete');


import fs from 'node:fs';
import path from 'node:path';
import {execFile} from 'node:child_process';
import {promisify} from 'node:util';
import {createHash} from 'node:crypto';
const run=promisify(execFile);
const dir='assets/research-evidence/pond-flexible-tail-forecast-ablation-v1';
const archive='assets/research-evidence/pond-flexible-tail-independent-speed-rate-v1';
const exe='build/flexible-tail/forecast-ablation-v1/replay.exe';
const hash=f=>createHash('sha256').update(fs.readFileSync(f)).digest('hex').toUpperCase();
const protectedFiles=JSON.parse(fs.readFileSync('assets/research-evidence/pond-flexible-tail-perimeter-mechanism-v1/receipt.json')).inputs;
const verify=()=>{for(const x of protectedFiles)if(hash(x.file)!==x.sha256)throw Error(x.file);};
const models=['build.ps1','response.h.inc','replay.cpp.inc'].map(x=>'tools/pond-flexible-tail-chooser/forecast-ablation/'+x);
const bindings=[exe,dir+'/protocol.md',...models].map(file=>({file,sha256:hash(file)}));
async function fixture(depth,name,mode){
 const p=path.join(archive,depth+'/baseline/states'), matches=fs.readdirSync(p).filter(x=>x.startsWith('approach_'+name+'-c120-'));
 if(matches.length!==1)throw Error('Ambiguous state');
 const state=path.join(p,matches[0]),fixture=depth+'-'+name, out=path.join(dir,fixture);
 const args=['flexible-tail-preview/live_data/fitted-gait.bin','flexible-tail-preview/live_data/exploration-motor-88.bin',state,'assets/research-evidence/pond-flexible-tail-request-early-v1/data/training',out,fixture,mode];
 const before=hash(state), t=performance.now();
 const result=await run(exe,args,{timeout:120000,windowsHide:true});
 if(hash(state)!==before)throw Error('State changed'); verify();
 fs.writeFileSync(out+'/run.json',JSON.stringify({fixture,mode,state,sha256:before,bindings,protectedFiles,wall_s:(performance.now()-t)/1000,stdout:result.stdout},null,2),{flag:'wx'});
 console.log(fixture,result.stdout.trim());
}
verify();
if(process.argv[2]==='diag')await fixture(80,'ccw','diag');
else if(process.argv[2]==='heldout'){
 const diag=JSON.parse(fs.readFileSync(dir+'/80-ccw/run.json'));if(JSON.stringify(bindings)!==JSON.stringify(diag.bindings))throw Error('Calibration binding differs');
 await Promise.all([[72,'cw'],[72,'ccw'],[75,'cw'],[75,'ccw'],[80,'cw']].map(x=>fixture(...x,'test')));
}else throw Error('Expected diag or heldout');

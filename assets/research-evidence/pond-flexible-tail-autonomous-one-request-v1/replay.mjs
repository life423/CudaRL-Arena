import fs from 'node:fs';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {execFileSync} from 'node:child_process';
import {createHash} from 'node:crypto';
const dir=path.dirname(fileURLToPath(import.meta.url)), repo=path.resolve(dir,'../../..');
const [step,depth,label,cue]=process.argv.slice(2),sub=path.join(dir,label);
const hash=f=>createHash('sha256').update(fs.readFileSync(f)).digest('hex').toUpperCase();
const prior=path.join(dir,'../pond-flexible-tail-request-early-v1/data/screen/step-'+step+'/approach');
const meta=JSON.parse(fs.readFileSync(prior+'/'+depth+'.receipt.json'));
const native=path.join(repo,'build/flexible-tail/request-diagnostic-v1/native/Release/request_development_trace.exe');
function verify(){for(const x of meta.inputs)if(hash(path.resolve(repo,x.file))!==x.hash)throw Error('Hash mismatch '+x.file);}
verify();fs.mkdirSync(sub);
if(cue)fs.writeFileSync(sub+'/one-choice.txt',cue+'\n');
const args=[...meta.args];args[4]=sub+'/assessment';
const start=performance.now();
execFileSync(native,args,{timeout:20000,windowsHide:true,cwd:repo});
verify();
for(const f of ['starts.csv','initial-physical-states.bin',...(!cue?['cases.csv']:[])])
 if(hash(prior+'/'+depth+'/'+f)!==hash(args[4]+'/'+f))throw Error('Archive mismatch '+f);
fs.writeFileSync(sub+'/receipt.json',JSON.stringify({native,native_sha256:hash(native),args,cue,inputs:meta.inputs,elapsed_s:(performance.now()-start)/1000},null,2));

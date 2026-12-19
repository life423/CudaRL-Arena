import { createHash } from 'node:crypto';
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import path from 'node:path';
import { spawn } from 'node:child_process';
import { fileURLToPath } from 'node:url';

export const repo=fileURLToPath(new URL('../../',import.meta.url));
export const study=path.join(repo,'build/flexible-tail/shore-boundary-v1');
export const native=path.join(study,'selection-build/Release/depth_eval.exe');
export const evidence=path.join(repo,'assets/research-evidence/pond-flexible-tail-three-depth-exploration-v1');
export const parent=path.join(evidence,'data/training/actor-128.bin');
export const gait=path.join(repo,'flexible-tail-preview/live_data/fitted-gait.bin');
export const motor=path.join(repo,'flexible-tail-preview/live_data/exploration-motor-88.bin');
export const fixture=mm=>mm===80?path.join(repo,'flexible-tail-preview/live_data/straight-evaluation-starts.bin'):
    path.join(evidence,'qualification/fixtures/shore-'+mm+'.bin');
export const hash=file=>createHash('sha256').update(readFileSync(file)).digest('hex').toUpperCase();

export function evaluate(actor,mm,out,mode,arg,seconds,executable=native) {
    mkdirSync(path.dirname(out),{recursive:true});
    const args=[gait,motor,actor,fixture(mm),out,'0',mode,String(arg)];
    const inputs=[executable,...args.slice(0,4)].map(file=>({file:path.relative(repo,file),hash:hash(file)}));
    const start=performance.now();
    return new Promise((resolve,reject)=>{
        const proc=spawn(executable,args,{cwd:repo,windowsHide:true,stdio:['ignore','pipe','pipe']});
        let stdout='',stderr='',timeout=false;
        proc.stdout.on('data',s=>{stdout+=s});proc.stderr.on('data',s=>{stderr+=s});
        const timer=setTimeout(()=>{timeout=true;proc.kill()},seconds*1000);
        proc.once('error',error=>{clearTimeout(timer);reject(error)});
        proc.once('close',(code,signal)=>{
            clearTimeout(timer);
            const receipt={inputs,args,stdout,stderr,code,signal,timeout,wall_s:(performance.now()-start)/1000};
            writeFileSync(out+'.receipt.json',JSON.stringify(receipt,null,2),{flag:'wx'});
            if(timeout || code!==0 || inputs.some(r=>hash(path.resolve(repo,r.file))!==r.hash))
                reject(Error('Native assessment failed at '+out+' '+stderr));
            else resolve(receipt);
        });
    });
}
if(process.argv[1] && path.resolve(process.argv[1])===fileURLToPath(import.meta.url) && process.argv[2]==='parent-hours')
    await evaluate(parent,80,path.join(study,'endurance/parent-128'),'--extended-hours',15,300);

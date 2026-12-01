// Decompose the already saved second actor step at the held-out observation.
// No parameters are written. All three parameter arrays below are read-only
// snapshots or an interpolation used to evaluate the directional derivative.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import {repo} from './shore-boundary-run.mjs';
import {csv} from './publication.mjs';
const base=path.join(repo,'assets/research-evidence');
const dir=path.join(base,'pond-flexible-tail-request-early-v1/data/training');
const out=path.join(base,'pond-flexible-tail-step-two-bank-diagnostic-v1');
const obs=csv(path.join(out,'credit/inputs.csv')).map(r=>Number(r.value));
const [inputs,hidden,actions]=[65,32,15],b1=inputs*hidden,w2=b1+hidden,b2=w2+actions*hidden;
function model(n){
    const buf=fs.readFileSync(path.join(dir,'optimizer-'+n+'.bin'));let pos=44;
    const array=()=>{const len=Number(buf.readBigUInt64LE(pos));pos+=8;
        const a=Float32Array.from({length:len},(_,i)=>buf.readFloatLE(pos+4*i));pos+=4*len;return a;};
    const weights=array();assert.equal(weights.length,b2+actions);array();
    const [lr,beta,beta2,eps]=Array.from({length:4},(_,i)=>buf.readFloatLE(pos+4*i));
    const age=buf.readInt32LE(pos+20);pos+=24;
    const m=array(),v=array(),age1=buf.readInt32LE(buf.length-16),age2=buf.readInt32LE(buf.length-12);
    return {weights,m,v,lr,beta,beta2,eps,age,age1,age2};
}
function forward(w,x){
    const h=new Float64Array(hidden),logits=new Float64Array(actions);
    for(let j=0;j<hidden;++j){let s=w[b1+j];for(let k=0;k<inputs;++k)s+=x[k]*w[j*inputs+k];h[j]=Math.tanh(s);}
    for(let j=0;j<actions;++j){let s=w[b2+j];for(let k=0;k<hidden;++k)s+=w[w2+j*hidden+k]*h[k];logits[j]=s;}
    return {h,logits};
}
const a=model(1),b=model(2),mid=Float64Array.from(a.weights,(v,i)=>(v+b.weights[i])*.5);
const {h}=forward(mid,obs),grad=new Float64Array(mid.length);
// Gradient of the 8 mm/s logit minus the 6 mm/s logit, both at +8 deg/s.
grad[b2+9]=1;grad[b2+4]=-1;
for(let j=0;j<hidden;++j){
    grad[w2+9*hidden+j]=h[j];grad[w2+4*hidden+j]=-h[j];
    const dz=(mid[w2+9*hidden+j]-mid[w2+4*hidden+j])*(1-h[j]*h[j]);grad[b1+j]=dz;
    for(let k=0;k<inputs;++k)grad[j*inputs+k]=obs[k]*dz;
}
let previous=0,current=0,linearized=0,maxWeightError=0;
for(let i=0;i<grad.length;++i){
    const col=i<inputs*hidden?i%inputs:-1,age=col>=35?b.age2:col>=32?b.age1:b.age;
    const scale=-b.lr/((1-b.beta**age)*(Math.sqrt(b.v[i]/(1-b.beta2**age))+b.eps));
    const momentum=b.beta*a.m[i],increment=b.m[i]-momentum;
    previous+=grad[i]*scale*momentum;current+=grad[i]*scale*increment;
    const actual=b.weights[i]-a.weights[i];linearized+=grad[i]*actual;
    maxWeightError=Math.max(maxWeightError,Math.abs(actual-scale*b.m[i]));
}
assert(maxWeightError<1e-6);
const margin=m=>{const {logits}=forward(m.weights,obs);return logits[9]-logits[4];};
const delta=margin(b)-margin(a);
assert(Math.abs(previous+current-delta)<1e-6);
const batch=fs.readFileSync(path.join(dir,'rollout.bin'));
assert.equal(batch.readBigUInt64LE(36),24576n*65n);
const input=new Float32Array(inputs);
let flips=0,kl=0;
for(let i=0;i<24576;++i){
    for(let k=0;k<inputs;++k)input[k]=batch.readFloatLE(44+4*(i*inputs+k));
    const x=forward(a.weights,input).logits,y=forward(b.weights,input).logits;
    const maxX=Math.max(...x),maxY=Math.max(...y);
    if(x.indexOf(maxX)!==y.indexOf(maxY))++flips;
    const logZ=v=>{const m=Math.max(...v);return m+Math.log(v.reduce((s,z)=>s+Math.exp(z-m),0));};
    const zx=logZ(x),zy=logZ(y);
    for(let j=0;j<actions;++j)kl+=Math.exp(x[j]-zx)*(x[j]-zx-y[j]+zy);
}
const totals={before_margin:margin(a),after_margin:margin(b),change:delta,midpoint_linearization:linearized,
    prior_first_moment_contribution:previous,second_minibatch_innovation_contribution:current,
    max_abs_parameter_delta_reconstruction_error:maxWeightError,greedy_flips_over_saved_observations:flips,
    observations:24576,mean_kl_step_1_to_2:kl/24576};
fs.writeFileSync(path.join(out,'optimizer-effect.json'),JSON.stringify(totals,null,2)+'\n',{flag:'wx'});
console.log(JSON.stringify(totals));

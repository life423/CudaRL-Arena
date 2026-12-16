import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import {spawn} from 'node:child_process';
import {createInterface} from 'node:readline';
import {fileURLToPath} from 'node:url';
import {repo, hash, gait, motor, evaluate} from './shore-boundary-run.mjs';
import {csv, stallPass} from './publication.mjs';
import {screenRequests} from './request-selection-screen.mjs';
import {compareProfiles} from './collector-profile.mjs';

const evidence = path.join(repo, 'assets/research-evidence');
const approach = process.argv[2] === '--approach-credit';
assert.equal(process.argv.length, approach ? 3 : 2, 'Only --approach-credit is supported');
const study = path.join(evidence, approach ? 'pond-flexible-tail-approach-credit-v1' : 'pond-flexible-tail-sequence-ppo-v1');
const profiles = path.join(repo,'build/flexible-tail/collector-speed-v1');
const baseline = path.join(profiles,'baseline');
const data = path.join(study, 'data');
const training = path.join(data, 'training');
const early = path.join(evidence, 'pond-flexible-tail-request-early-v1/data');
const cool = path.join(evidence, 'pond-flexible-tail-temperature-v1/data/0.5');
const credit = path.join(evidence, 'pond-flexible-tail-credit-window-v1/data');
const starts = path.join(evidence, 'pond-flexible-tail-reliable-chooser-v1/data/inputs/train-worlds.bin');
const executable = (study, file) => path.join(repo, 'build/flexible-tail', study, 'native/Release', file);
const trainer = approach ? path.join(profiles,'lesson/Release/request_early_checkpoints.exe')
    : executable('sequence-ppo-v1', 'request_early_checkpoints.exe');
const sampled = executable('temperature-v1', 'request_sampled_temperature.exe');
const evaluator = executable('credit-window-v1', 'pond_flexible_tail_rate_evaluate.exe');
const read = file => JSON.parse(fs.readFileSync(file, 'utf8'));
const save = (file, obj) => fs.writeFileSync(path.join(data, file), JSON.stringify(obj, null, 2)+'\n', {flag:'wx'});
const task = read(path.join(evidence, 'pond-flexible-tail-request-selection-v1/data/training/result.json')).task;
const reference = read(path.join(cool,'step-0.json'));
const bindings = [...read(path.join(early,'bindings.json')), ...read(path.join(early,'checkpoint-hashes.json'))];
if(approach){
    compareProfiles(baseline,path.join(profiles,'proof-run'));
    const deployment=read(path.join(repo,'flexible-tail-preview/live_data/exploration-deployment.json'));
    bindings.push(...deployment.files.map(({path:file,sha256})=>({file,sha256})));
    for(const file of [path.join(baseline,'trace.bin'),path.join(baseline,'post.bin'),
        ...['src/environment/flexible_tail_clearance.h','src/rl/flexible_tail_rate_chooser.h',
            'src/rl/flexible_tail_fast_steering.h','src/rl/flexible_tail_transition.h',
            'src/rl/flexible_tail_dual_forecast.h','tools/pond-flexible-tail-chooser/clearance-prefetch.cuh',
            'tools/pond-flexible-tail-chooser/CMakeLists.txt'].map(p=>path.join(repo,p))]){
        bindings.push({file:path.relative(repo,file),sha256:hash(file)});
    }
}
for (const file of [trainer, sampled, evaluator, starts, path.join(study,'protocol.md'), fileURLToPath(import.meta.url),
    path.join(repo,'tools/pond-flexible-tail-chooser/train.cu'), path.join(repo,'tools/pond-flexible-tail-chooser/request-early-checkpoints.cu')]) {
    bindings.push({file:path.relative(repo,file),sha256:hash(file)});
}
function verify() {
    for (const pin of bindings) assert.equal(hash(path.resolve(repo,pin.file)), pin.sha256, pin.file);
}
function copy(name) {
    const from = path.join(early,'training',name);
    const to = path.join(data,name);
    fs.copyFileSync(from, to, fs.constants.COPYFILE_EXCL);
    assert.equal(hash(from), hash(to));
    return to;
}
async function assess(step) {
    const name = 'step-'+step;
    const actor = path.join(training,'actor-'+step+'.bin');
    const fixed = await screenRequests(name, actor, data, credit, evaluator);
    if (step===0) assert.deepEqual(fixed, reference.fixed);
    const groups = [];
    for (const seed of [0x74bd1121,0x74bd1122]) {
        const results = await Promise.all([72,75,80].map(async mm => {
            const dest = path.join(data,'sampled',name,String(seed),String(mm));
            await evaluate(actor, mm, dest, '--sampled-cool', seed, 75, sampled);
            const rows = csv(path.join(dest,'cases.csv'));
            assert.equal(rows.length,8);
            return {rows, starts:hash(path.join(dest,'starts.csv'))};
        }));
        groups.push(...results);
    }
    assert.deepEqual(groups.map(g=>g.starts),reference.starts);
    const cases = groups.flatMap(g=>g.rows);
    const safe = r => r.fault==='0' && r.pass==='1' && Number(r.min_clearance_mm)>0 && stallPass(r);
    const bank = cases.filter(r=>r.suite!=='interior' && safe(r)).length;
    const interior = cases.filter(r=>r.suite==='interior' && safe(r)).length;
    const losses = fixed.failures.filter(f=>!reference.fixed.failures.some(old=>
        old.suite===f.suite && old.depth_mm===f.depth_mm && old.case===f.case && old.fault===f.fault));
    const retained = fixed.retained && losses.length===0 &&
        bank>=reference.sampled_bank && interior>=reference.sampled_interior;
    const eligible = retained && fixed.eligible && bank>reference.sampled_bank;
    return {step,fixed,sampled_bank:bank,sampled_interior:interior,losses,retained,eligible};
}

verify();
assert.equal(hash(path.join(early,'training/actor-1.bin')),reference.fixed.actor);
fs.mkdirSync(data);
const args = [gait,motor,starts,copy('post-collection.bin'),copy('optimizer-1.bin'),training,task,'0.5',
    ...(approach ? ['--approach-credit',baseline] : ['--full-rollout'])];
save('bindings.json',{bindings,trainer,args,watchdog_s:900});
const begin = performance.now();
const child = spawn(trainer,args,{cwd:repo,windowsHide:true,stdio:['pipe','pipe','pipe']});
const lines = createInterface({input:child.stdout})[Symbol.asyncIterator]();
child.stderr.pipe(fs.createWriteStream(path.join(data,'stderr.txt'),{flags:'wx'}));
const closed = new Promise(resolve=>child.once('close',(code,signal)=>resolve({code,signal})));
const timer = setTimeout(()=>child.kill(),900000);
const scores = [];
let before = begin;
let selected = null;
try {
    for (let step=0;step<=4;++step) {
        const line = await lines.next();
        assert.equal(line.value,'SCREEN '+step);
        const start = performance.now();
        const score = await assess(step);
        verify();
        score.trainer_wall_s = (start-before)/1000;
        score.assessment_wall_s = (performance.now()-start)/1000;
        scores.push(score);
        save('step-'+step+'.json',score);
        if (step && score.eligible) selected = {step,sha256:score.fixed.actor};
        const stop = !score.retained || !!selected || step===4;
        console.log(JSON.stringify({step,heldOut:score.fixed,bank:score.sampled_bank,interior:score.sampled_interior,stop}));
        before = performance.now();
        child.stdin.write((stop?'stop ':'continue ')+step+'\n');
        if (stop) break;
    }
    const steps = scores.length-1;
    const end = await lines.next();
    assert(end.value?.startsWith('CLOSED '+steps+' '+steps+' '));
    assert.equal((await closed).code,0);
    verify();
    const history = csv(path.join(training,'optimizer.csv'));
    assert.equal(history.length,steps);
    for (const [i,row] of history.entries()) {
        assert.equal(Number(row.epoch),i+1);
        assert.equal(Number(row.step),i+1);
        assert.equal(Number(row.actor_adam_steps),Number(row.critic_adam_steps));
        assert(Number(row.exact_kl)<=.05);
    }
    const files = fs.readdirSync(training).map(file=>({file,sha256:hash(path.join(training,file))}));
    save('result.json',{scores,selected,history,files,elapsed_s:(performance.now()-begin)/1000});
} catch(error) {
    child.kill();
    await closed;
    save('failure.json',{message:error.message,scores});
    throw error;
} finally {
    clearTimeout(timer);
}

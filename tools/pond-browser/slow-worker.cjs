// Make every native step really take `rate` times as long inside the worker.
const assert=require('node:assert/strict');
const call='const p = model._swim_step();';
exports.slowWorker=(source,rate)=>{
  assert(source.includes(call));
  return source.replace(call,'const begun=performance.now(); '+call+
    ' for(const end=begun+(performance.now()-begun)*'+rate+';performance.now()<end;);');
};

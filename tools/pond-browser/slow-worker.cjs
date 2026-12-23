// Make every native step really take `rate` times as long inside the worker,
// or at least `ms` milliseconds, which does not depend on this computer's speed.
const assert=require('node:assert/strict');
const call='const p = model._swim_step();';
exports.slowWorker=(source,rate,ms=0)=>{
  assert(source.includes(call));
  return source.replace(call,'const begun=performance.now(); '+call+
    ' for(const end=begun+Math.max((performance.now()-begun)*'+rate+','+ms+');performance.now()<end;);');
};

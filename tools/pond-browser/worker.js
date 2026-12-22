// One worker per visible pond. Only advance on request, never on a timer.
importScripts('swim.js');
let model;
onmessage = async ({data: count}) => {
  try {
    if (!Number.isInteger(count) || count<1 || count>6) throw Error('Invalid step count');
    if (!model) {
      model = await Swimmer();
      if (!model._begin_swim()) throw Error('Invalid swim inputs');
    }
    const poses=[];
    const start = performance.now();
    for(let i=0;i<count;i++) {
      const p = model._swim_step();
      if (!p) throw Error('Native guard stopped the swim');
      const pose = model.HEAPF32.slice(p / 4, p / 4 + 31);
      if (!pose.every(Number.isFinite) || pose[26] !== 64) throw Error('Unexpected physical step');
      poses.push(pose);
    }
    postMessage({poses, cost: performance.now() - start, heap: model.HEAPF32.byteLength});
  } catch (e) {
    postMessage({error: String(e)});
  }
};

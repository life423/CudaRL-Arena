// One worker per visible pond. No timers run here without a request from the page.
importScripts('swim.js');
let model;
onmessage = async () => {
  try {
    if (!model) {
      model = await Swimmer();
      if (!model._begin_swim()) throw Error('Invalid swim inputs');
    }
    const start = performance.now();
    const p = model._swim_step();
    if (!p) throw Error('Native guard stopped the swim');
    const pose = model.HEAPF32.slice(p / 4, p / 4 + 28);
    if (!pose.every(Number.isFinite) || pose[26] !== 64) throw Error('Unexpected physical step');
    postMessage({pose, cost: performance.now() - start, heap: model.HEAPF32.byteLength});
  } catch (e) {
    postMessage({error: String(e)});
  }
};

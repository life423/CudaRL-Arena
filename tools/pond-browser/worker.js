// One worker per visible pond. Only advance on request, never on a timer.
importScripts('swim.js');
let model;
// The host doesn't compress WebAssembly, so ask for a zipped copy, half the size.
// Anything unexpected falls back to the plain file.
async function unzipped() {
  try {
    const reply=await fetch('swim.wasm.gz');
    if(!reply.ok)return {};
    let bytes=await reply.arrayBuffer();
    // The live host labels the file so the browser unzips it. Others leave it zipped.
    if(new Uint8Array(bytes)[0]===0x1f)
      bytes=await new Response(new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();
    // WebAssembly always starts with these four bytes.
    if(new DataView(bytes).getUint32(0)!==0x0061736d)return {};
    return {wasmBinary:bytes};
  } catch {return {};}
}
// Start loading at once, alongside the pictures.
const loading=unzipped().then(Swimmer);
loading.catch(()=>{}); // Reported by the first request.
onmessage = async ({data: count}) => {
  try {
    if (!Number.isInteger(count) || count<1 || count>6) throw Error('Invalid step count');
    if (!model) {
      model = await loading;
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

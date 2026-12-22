// Run with Playwright's Chromium against serve.mjs. CPU time includes browser processes.
const { chromium }=require(process.env.PW || 'playwright');
const assert=require('node:assert/strict');
const fs=require('node:fs');
const {slowWorker}=require('./slow-worker.cjs');
const root='http://127.0.0.1:43762/?test=';
const sleep=ms=>new Promise(r=>setTimeout(r,ms));
async function test(browser,system,name,width,rate=1) {
  const page=await browser.newPage({viewport:{width,height:900},hasTouch:width<600,
    reducedMotion:name==='reduced'?'reduce':'no-preference'});
  const errors=[];
  page.on('pageerror',e=>errors.push(e.message));
  const cdp=await page.context().newCDPSession(page);
  // Chrome's CPU throttle only slows the page, so slow the swimmer's worker too.
  if(rate>1) {
    await cdp.send('Emulation.setCPUThrottlingRate',{rate});
    await page.route('**/worker.js',async r=>r.fulfill({contentType:'text/javascript',body:slowWorker(await (await r.fetch()).text(),rate)}));
  }
  if(name==='blocked') await page.route('**/swim.wasm',r=>r.abort());
  if(name==='overbudget') await page.route('**/worker.js',async r=>{
    const src=await (await r.fetch()).text();
    await r.fulfill({contentType:'text/javascript',body:src.replace('cost: performance.now() - start','cost: 12')});
  });
  const get=()=>page.evaluate(()=>window.swimStats);
  // Compare the same processes at both endpoints. Never subtract the lifetime
  // CPU time of a process which exited during sampling.
  const cpu=async()=>new Map((await system.send('SystemInfo.getProcessInfo')).processInfo.map(p=>[p.id,p.cpuTime]));
  try {
    if(name==='saveData') await page.addInitScript(()=>Object.defineProperty(navigator,'connection',{value:{saveData:true}}));
    await page.goto(root+name);
    if(['saveData','reduced','blocked','overbudget'].includes(name)) {
      await sleep(2200);
      const s=await get();
      assert.equal(s.state,'photo'); assert.equal(await page.locator('canvas').count(),0);
      assert(await page.locator('.image-mat img').evaluate(i=>i.complete && i.naturalWidth>0));
      if(name==='reduced' || name==='saveData')assert.equal(s.ticks,0);
      if(name==='overbudget')assert.equal(s.reason,'probe budget');
      if(name==='blocked')assert(s.reason);
      return {name,reason:s.reason,ticks:s.ticks};
    }
    await sleep(3500);
    const before=await get(), startCPU=await cpu(), start=performance.now();
    await sleep(10000);
    const endCPU=await cpu(), seconds=(performance.now()-start)/1000, after=await get();
    let cpuTime=0, matched=0;
    for(const [id,time] of endCPU) if(startCPU.has(id)) {
      cpuTime+=time-startCPU.get(id);
      matched++;
    }
    const result={name,width,rate,seconds,corePercent:cpuTime<0 ? null : 100*cpuTime/seconds,
      unmatched:startCPU.size+endCPU.size-2*matched,
      state:after.state,reason:after.reason,firstVisibleMs:after.visibleAt,heap:after.heap,
      steps:after.ticks-before.ticks,simulatedSeconds:(after.ticks-before.ticks)*.08,
      fps:(after.frames-before.frames)/seconds,decisions:after.decisions,
      maxBatch:after.maxBatch,decisionJumps:after.decisionJumps};
    if(name==='still') {assert.equal(after.ticks,0);return result;}
    assert.equal(after.state,'live',after.reason);
    const touchFirst=await page.evaluate(()=>matchMedia('(pointer: coarse) and (hover: none)').matches);
    assert.equal(await page.locator('.swim-zoom button').nth(1).textContent(),touchFirst?'3×':'1×');
    assert.equal(after.substeps,64*after.ticks); assert(after.decisions>=2);
    assert(after.maxBatch>=1 && after.maxBatch<=6); assert.equal(after.decisionJumps,0);
    assert.notDeepEqual(after.first,after.last);
    for (const key of ['cost','paint','intervals','roundTrip']) {
      const a=after[key].slice(before[key].length).sort((a,b)=>a-b);
      result[key]={mean:a.reduce((x,y)=>x+y,0)/a.length,p95:a[Math.floor(a.length*.95)]};
    }
    await page.locator('.hero-figure').screenshot({path:'build/pond-browser/final-'+name+'.png'});
    await page.locator('.swim-toggle').click();
    await sleep(200);const paused=await get();await sleep(450);
    assert.equal((await get()).ticks,paused.ticks);
    await page.locator('.swim-toggle').click();await sleep(350);
    assert((await get()).ticks>paused.ticks);
    await page.evaluate(()=>{document.documentElement.style.scrollBehavior='auto';scrollTo(0,document.body.scrollHeight)});
    await sleep(300);const hidden=await get();await sleep(450);
    assert.equal((await get()).ticks,hidden.ticks);assert.equal(hidden.state,'paused');
    await page.evaluate(()=>scrollTo(0,0));await sleep(550);
    assert((await get()).ticks>hidden.ticks);
    await page.emulateMedia({reducedMotion:'reduce'});
    await sleep(200);assert.equal((await get()).state,'photo');
    assert.deepEqual(errors,[]);
    return result;
  } finally {await page.close();}
}
(async()=>{
  const b=await chromium.launch({executablePath:process.env.CHROME,args:['--disable-gpu']});
  const system=await b.newBrowserCDPSession();
  try {
    for(const config of [['still',1440],['desktop',1440],['phone',390],['slowed',1440,4],['reduced',390],['saveData',390],['blocked',1440],['overbudget',1440]]) {
      const result=await test(b,system,...config);
      console.log(JSON.stringify(result));
      fs.writeFileSync('build/pond-browser/final-'+config[0]+'.json',JSON.stringify(result,null,2));
    }
  }finally { await b.close(); }
})().catch(e=>{console.error(e);process.exitCode=1});

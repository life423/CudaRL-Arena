// Startup, fallback and pacing checks in an emulated phone. Run serve.mjs first.
// PW may point at an installed Playwright and CHROME at an installed browser. Pass case names to run only those.
const {chromium}=require(process.env.PW || 'playwright');
const assert=require('node:assert/strict');
const {gzipSync}=require('node:zlib');
const fs=require('node:fs');
const {slowWorker}=require('./slow-worker.cjs');
const root='http://127.0.0.1:43762/';
const pose=JSON.parse(fs.readFileSync('tools/pond-browser/first-pose.json'));
const js=body=>({contentType:'text/javascript',body});
// A stand-in worker reports a chosen cost for request i without spending it.
const fake=cost=>js('let i=0;onmessage=({data:n})=>{i++;const cost='+cost+
  ';if(cost<0)return postMessage({error:"test"});postMessage({poses:Array.from({length:n},()=>new Float32Array('+
  JSON.stringify(Array.isArray(pose)?pose:pose.pose)+')),cost:n*cost,heap:8388608})}');
// The same stand-in, but each request really takes `ms` of worker time.
const spend=(cost,ms)=>js(fake(cost).body.replace('i++;','i++;for(const end=performance.now()+('+ms+');performance.now()<end;);'));
// Holds back replies between "hold" and "go", like a tab the browser put to sleep.
const held=js(fake('.5').body.replace('postMessage({poses','reply({poses')+
  ';let holding=false,kept=[];const reply=m=>holding?kept.push(m):postMessage(m);'+
  'new BroadcastChannel("swim-test").onmessage=({data})=>{holding=data==="hold";if(!holding)for(const m of kept.splice(0))postMessage(m);};');
const still='Still picture · ';
const cases={
  async reduced(t) {
    await t.open({reducedMotion:'reduce'});
    await t.idleStill('reduced motion is on');
    await t.play.tap(); await t.live();
    await t.page.locator('.swim-zoom button').nth(2).tap();
    await t.page.getByText('4×',{exact:true}).waitFor();
    await t.toggle.tap(); await t.status('Swim paused');
  },
  async touchCamera(t) {
    await t.open(); await t.live();
    const buttons=t.page.locator('.swim-zoom button'), reset=buttons.nth(1);
    assert.equal(await reset.textContent(),'3×');
    await t.toggle.tap(); await t.status('Swim paused');
    await buttons.first().tap(); assert.equal(await reset.textContent(),'2×');
    await t.page.setViewportSize({width:915,height:412});
    assert.equal(await reset.textContent(),'2×');
    await reset.tap(); assert.equal(await reset.textContent(),'1×');
    assert(await buttons.first().isDisabled());
    await buttons.last().tap(); assert.equal(await reset.textContent(),'1.5×');
    await t.page.setViewportSize({width:412,height:915});
    await t.toggle.tap(); await t.live();
    assert.equal(await reset.textContent(),'1.5×');
  },
  async saver(t) {
    await t.page.addInitScript(()=>Object.defineProperty(navigator,'connection',{value:{saveData:true}}));
    await t.open();
    await t.idleStill('data saver is on');
    await t.play.focus(); await t.page.keyboard.press('Enter'); await t.live();
    assert.equal(await t.focused(),'Pause swim');
    await t.page.keyboard.press('Space'); await t.status('Swim paused');
    assert.equal(await t.focused(),'Resume swim');
  },
  // Real native steps, slowed inside the worker.
  async slow4(t) {
    await t.slow(4); await t.open(); await t.live();
  },
  // 18 ms is over every automatic limit and under the 20 ms that Play allows.
  async slow18ms(t) {
    await t.slow(1,18); await t.open('','?test=phone');
    await t.stops(6000);
    assert.equal((await t.stats()).reason,'probe budget');
    await t.play.tap(); await t.live('1×');
  },
  // Around 9 ms a step. One start-up reading within 8 ms is enough to begin at
  // 2×, and 9.5 ms steps then keep swimming with frames on time, for about a
  // quarter of one core. Without such a reading the picture stays still.
  async borderline(t) {
    const cost='i<=21?8.9:i<=31?6.7:9.5';
    await t.worker(spend(cost,cost)); await t.open('','?test=phone'); await t.live('2×');
    await t.page.waitForTimeout(6000); await t.live('2×');
    const s=await t.stats(), gaps=s.intervals.slice().sort((a,b)=>a-b);
    assert.equal(s.reason,undefined); assert.equal(s.frameMs,30);
    assert(gaps[gaps.length>>1]<=50,'median gap '+gaps[gaps.length>>1]);
    await t.worker(spend('9','9')); await t.open('','?test=phone');
    await t.stops(4000);
    const still=await t.stats();
    assert.equal(still.reason,'probe budget'); assert.equal(still.ticks,31);
  },
  async impossible(t) {
    await t.worker(fake('100')); await t.open();
    await t.stops(4000);
    await t.play.tap(); await t.status('Loading the swim…');
    await t.stops(4000);
  },
  // Measuring must end. Slow replies stop at the three-second limit, not after
  // ten steps, and a cost near the limit is measured three times, not for ever.
  async measuringEnds(t) {
    await t.worker(spend('400','400')); await t.open('','?test=phone');
    await t.stops(6000);
    let s=await t.stats();
    assert.equal(s.reason,'probe budget'); assert(s.ticks<=10,'ticks '+s.ticks);
    await t.worker(spend('30','30')); await t.open('','?test=phone');
    await t.stops(5000);
    s=await t.stats();
    assert.equal(s.reason,'probe budget'); assert.equal(s.ticks,31);
  },
  // A device that turns out too weak after starting: about five seconds.
  async weakSteps(t) {
    await t.worker(fake('i<=11?5:40')); await t.open('','?test=phone'); await t.live();
    const begun=Date.now(); await t.stops(8000);
    assert(Date.now()-begun>4000);
    assert.equal((await t.stats()).reason,'sustained cost');
  },
  // Drawing too slow even at half rate: about three seconds at each rate.
  async weakFrames(t) {
    await t.drawing(7); await t.worker(fake('.3')); await t.open('','?test=phone'); await t.live();
    const begun=Date.now(); await t.stops(9500);
    assert(Date.now()-begun>4500);
    const s=await t.stats();
    assert.equal(s.reason,'frame budget'); assert.equal(s.frameMs,60);
  },
  // 4 ms an image halves the rate and keeps it halved.
  async halfRate(t) {
    await t.drawing(4); await t.worker(fake('.3')); await t.open('','?test=phone'); await t.live();
    await t.rate(60,6000);
    await t.page.waitForTimeout(23000); await t.live();
    const s=await t.stats(), gaps=s.intervals.slice(-100).sort((a,b)=>a-b);
    assert.equal(s.frameMs,60);
    assert(gaps[50]>=55 && gaps[50]<=100,'median gap '+gaps[50]);
  },
  // Desktop starts at 2× however fast it is. The button steps through the speeds.
  async calmDesktop(t) {
    const dial=t.page.locator('.swim-speed');
    await t.worker(fake('.3')); await t.open('','?test=desktop'); await t.live('2×');
    const begun=await t.stats(), at=Date.now();
    await t.page.waitForTimeout(4000);
    const rate=((await t.stats()).ticks-begun.ticks)*80/(Date.now()-at);
    assert(rate>1.7 && rate<2.3,'measured '+rate);
    for(const next of [3,6,12,1,2,3]){await dial.click(); await t.live(next+'×');assert.equal(await dial.innerText(),next+'× speed');}
    await dial.focus(); await t.page.keyboard.press('Enter'); await t.live('6×');
    assert.equal(await t.focused(),'6× speed');
    // Changing it while paused waits for Resume.
    await t.toggle.click(); await dial.click(); await t.status('Swim paused',500);
    await t.toggle.click(); await t.live('12×');
    assert.equal((await t.stats()).decisionJumps,0);
  },
  // A tablet is a larger screen too.
  async calmTablet(t) {
    await t.worker(fake('.3')); await t.open(); await t.live('2×');
    await t.page.locator('.swim-speed').tap(); await t.live('3×');
  },
  // A pick is a real try. One that is too fast eases back and says so.
  async speedLimits(t) {
    const dial=t.page.locator('.swim-speed');
    await t.worker(fake('5')); await t.open(); await t.top();
    await t.slower(12,8);
    for(const next of [1,3]){await dial.tap(); await t.live(next+'×');}
    // Never speed up past the pick.
    await t.worker(fake('.3')); await t.open(); await t.top();
    await dial.tap(); await t.live('1×');
    await t.page.waitForTimeout(12000); await t.live('1×');
  },
  // Phones run steps slowly while there is little to do. A slow pick must not
  // look like a slow phone, or there would be no way back up.
  async idlePhone(t) {
    const dial=t.page.locator('.swim-speed');
    await t.worker(fake('(()=>{const now=performance.now(),gap=now-(self.last||0);self.last=now;return gap>60?12:6;})()'));
    await t.open(); await t.live('3×');
    for(const next of [6,12]){await dial.tap(); await t.live(next+'×');}
    await t.slower(12,8); await dial.tap(); await t.live('1×');
    await t.page.waitForTimeout(6000); await t.live('1×');
    assert(await dial.isEnabled());
    await dial.tap(); await t.live('3×');
    await t.page.waitForTimeout(6000); await t.live('3×');
  },
  // Screen readers and scripts scroll controls into view. The picture must stay put.
  async staysPut(t) {
    await t.worker(fake('.3')); await t.open(); await t.live();
    for(const block of ['start','center','end'])
      assert.equal(await t.page.evaluate(b=>{document.querySelector('.swim-speed').scrollIntoView({block:b,behavior:'instant'});return document.querySelector('.image-mat').scrollTop;},block),0);
  },
  // Big screens start with a sharper picture. It goes first, before the rate.
  async sharpFirst(t) {
    const longest=()=>t.page.evaluate(()=>{const c=document.querySelector('.image-mat canvas');return Math.max(c.width,c.height);});
    await t.drawing(4); await t.worker(fake('.3')); await t.open('','?test=desktop'); await t.live();
    assert.equal(await longest(),1280);
    await t.page.waitForFunction(()=>document.querySelector('.image-mat canvas').width===840,null,{timeout:6000});
    assert.equal((await t.stats()).frameMs,30);
    await t.rate(60,6000); await t.live();
    assert.equal(await longest(),840);
  },
  // After a good stretch the full rate returns. The next wait is twice as long.
  async fullRate(t) {
    await t.drawing(4); await t.worker(fake('.3')); await t.open('','?test=phone'); await t.live();
    await t.rate(60,6000); await t.page.evaluate(()=>{window.drawMs=0;});
    const begun=Date.now(); await t.rate(30,32000);
    assert(Date.now()-begun>19000);
    await t.page.waitForTimeout(1500);
    const gaps=(await t.stats()).intervals.slice(-30).sort((a,b)=>a-b);
    assert(gaps[15]<=50,'median gap '+gaps[15]);
    await t.page.evaluate(()=>{window.drawMs=4;}); await t.rate(60,6000);
    await t.page.evaluate(()=>{window.drawMs=0;});
    await t.page.waitForTimeout(25000); assert.equal((await t.stats()).frameMs,60);
    await t.live();
  },
  // A hidden tab may hold back a reply for as long as it likes. In view, two
  // seconds without one stops the swim.
  async hiddenReply(t) {
    await t.worker(held); await t.open('','?test=phone'); await t.live();
    const send=word=>t.page.evaluate(w=>{(window.line??=new BroadcastChannel('swim-test')).postMessage(w);},word);
    const hide=away=>t.page.evaluate(v=>{
      Object.defineProperty(document,'hidden',{value:v,configurable:true});
      document.dispatchEvent(new Event('visibilitychange'));
    },away);
    await send('hold'); await t.page.waitForTimeout(400); await hide(true);
    await t.page.waitForTimeout(3500);
    let s=await t.stats(); assert.equal(s.reason,undefined); assert.equal(s.state,'paused');
    await hide(false); await send('go'); await t.live();
    await t.page.waitForTimeout(1000); await t.live();
    assert((await t.stats()).ticks>s.ticks);
    await send('hold'); await t.page.waitForTimeout(400); await hide(true);
    await t.page.waitForTimeout(3000); await hide(false);
    const begun=Date.now(); await t.stops(3500);
    assert(Date.now()-begun>1500);
    assert.equal((await t.stats()).reason,'worker timeout');
  },
  // Play allows 20 ms a step. The automatic start never does.
  async playLimit(t) {
    for(const [cost,ok] of [[20,true],[20.1,false]]) {
      await t.worker(fake(cost)); await t.open();
      await t.still('too slow on this device');
      await t.play.tap(); await t.status('Loading the swim…');
      if(ok)await t.live('1×'); else await t.still('too slow on this device');
    }
  },
  // A chosen swim that becomes too costly stops and can be tried again.
  async playSustained(t) {
    await t.page.emulateMedia({reducedMotion:'reduce'});
    await t.worker(fake('i<30?12:40')); await t.open();
    await t.still('reduced motion is on');
    await t.play.tap(); await t.live('1×');
    await t.stops(8500);
    await t.play.tap(); await t.live('1×');
  },
  // Each paint draws two images. 4 ms each draws less often but keeps swimming.
  // 7 ms each stops the automatic swim; a chosen one keeps going, answers
  // Pause, and stops at 15 ms each.
  async playFrames(t) {
    await t.drawing(4);
    await t.worker(fake('.3')); await t.open(); await t.live();
    await t.page.waitForTimeout(8000); await t.live();
    await t.page.evaluate(()=>{window.drawMs=7;});
    await t.stops(5000);
    await t.play.tap(); await t.live();
    await t.page.waitForTimeout(8000); await t.live();
    await t.toggle.tap(); await t.status('Swim paused',500);
    await t.toggle.tap(); await t.live();
    await t.page.evaluate(()=>{window.drawMs=15;});
    await t.stops(3000);
  },
  // Brief trouble is not a slow device: a slow first second, one very slow
  // step, one late reply and a burst of late frames must all keep swimming at
  // the same speed and the full frame rate.
  async briefTrouble(t) {
    await t.worker(fake('i<=11?30:i===150?400:.5')); await t.open('','?test=phone'); await t.top();
    await t.page.waitForTimeout(3000); await t.live('12×');
    assert((await t.stats()).cost.includes(400));
    await t.worker(spend('.5','i===150?1200:0'));
    await t.open('','?test=phone'); await t.top(); await t.page.waitForTimeout(4000); await t.live('12×');
    assert((await t.stats()).roundTrip.some(x=>x>=1200));
    await t.page.evaluate(()=>{const begun=performance.now();
      const id=setInterval(()=>{const now=performance.now();if(now-begun>1500)clearInterval(id);
        else for(const end=now+75;performance.now()<end;);},80);});
    // The rate must hold through the burst, not just afterwards.
    for(let i=0;i<20;i++) {
      assert.equal((await t.stats()).frameMs,30);
      await t.page.waitForTimeout(200);
    }
    await t.live('12×');
  },
  async download(t) {
    await t.page.route('**/swim.wasm*',r=>r.abort()); await t.open();
    await t.still('the swim couldn’t load');
    await t.page.unroute('**/swim.wasm*');
    await t.play.tap(); await t.live();
  },
  // Without the zipped copy, or with a damaged one, the plain file still works.
  async plainFile(t) {
    let plain=0;
    await t.page.route('**/swim.wasm',r=>{plain++;return r.continue();});
    await t.page.route('**/swim.wasm.gz',r=>r.fulfill({status:404})); await t.open(); await t.live();
    await t.page.route('**/swim.wasm.gz',r=>r.fulfill({body:'not zipped'})); await t.open(); await t.live();
    assert.equal(plain,2);
  },
  // One small download is enough, whether the browser or the page unzips it.
  async zippedFile(t) {
    let plain=0, zipped=0;
    await t.page.route('**/swim.wasm',r=>{plain++;return r.continue();});
    await t.page.route('**/swim.wasm.gz',r=>{zipped++;return r.continue();}); await t.open(); await t.live();
    const wasm=await (await t.page.request.get(root+'swim.wasm')).body();
    await t.page.route('**/swim.wasm.gz',r=>{zipped++;return r.fulfill({contentType:'application/octet-stream',body:gzipSync(wasm)});});
    await t.open(); await t.live();
    assert.deepEqual([plain,zipped],[0,2]);
  },
  async module(t) {
    await t.page.route('**/scene.js',r=>r.abort()); await t.open();
    await t.still('the swim couldn’t load');
    await t.page.unroute('**/scene.js');
    await t.play.tap(); await t.live();
  },
  async late(t) {
    await t.page.route('**/swim.wasm*',async r=>{await new Promise(f=>setTimeout(f,5000));await r.continue();});
    await t.open();
    await t.status('Loading the swim…',600);
    await t.live();
  },
  async limits(t) {
    for(const [cost,speed] of [[.5,3],[2,3],[6.42,3],[8,3],[8.1,0],['(i===4?30:.5)',3]]) {
      await t.worker(fake(cost)); await t.open();
      if(speed)await t.live(speed+'×'); else await t.still('too slow on this device');
    }
  },
  // Reported milliseconds only. The first very slow step is ignored. After a
  // 5 ms probe the second gives exactly 0.9*5+0.1*105 = 15. Hold the boundary,
  // then cross it: about two seconds at 15, then five more before the stop.
  async automaticFloor(t) {
    await t.worker(fake('i<=11?5:i<=13?105:i<=140?15:15.1'));
    await t.open(); await t.live('1×');
    await t.page.waitForTimeout(6000); await t.live('1×');
    await t.stops(3500);
  },
  // Start at 3×, then reproduce the repeated ~12 ms steps seen on the Pixel.
  // A late worker error must still stop the swim and preserve its own reason.
  async floorTransition(t) {
    await t.worker(fake('i<=80?3:i<=190?12:-1'));
    await t.open(); await t.live('3×');
    await t.live('1×'); await t.page.waitForTimeout(6000); await t.live('1×');
    await t.still('the swim stopped');
  },
  async stopped(t) {
    await t.worker(fake('i>150?-1:.3')); await t.open(); await t.top();
    await t.page.locator('.swim-zoom button').nth(2).focus();
    await t.still('the swim stopped');
    assert.equal(await t.focused(),'Play swim');
  },
  async motionOff(t) {
    await t.worker(fake('.3')); await t.open(); await t.live('3×');
    await t.page.emulateMedia({reducedMotion:'reduce'});
    await t.still('reduced motion is on');
  },
  // Slow steps, then fast ones: back up one level after ten calm seconds, not before.
  async recovery(t) {
    await t.worker(fake('i<=11?8:i<150?11:.3')); await t.open(); await t.live('3×'); await t.live('1×');
    const begun=Date.now();
    await t.status('Live · 2× speed',30000);
    assert(Date.now()-begun>9000);
  },
  async fastestRecovery(t) {
    await t.worker(fake('i<150?.3:i<250?6:.3')); await t.open(); await t.top();
    await t.slower(12,8);
    await t.status('Live · 12× speed',30000);
  },
  // Costs that wander across a limit must not make the pace jump about.
  async steady(t) {
    await t.worker(fake('i%60<30?1.8:2.2')); await t.open(); await t.live();
    const before=(await t.captions()).length;
    await t.page.waitForTimeout(6000);
    assert((await t.captions()).length-before<=1);
  }
};
// Without one of these the swim can't run: explain it, offer no dead button.
for(const api of ['WebAssembly','Worker','IntersectionObserver','ResizeObserver'])
  cases['no'+api]=async t=>{
    await t.page.addInitScript(name=>{delete window[name];},api);
    await t.open();
    assert.equal(await t.page.evaluate(name=>typeof window[name],api),'undefined');
    await t.idleStill('this browser can’t run the swim',0);
  };
async function run(browser,name) {
  const context=await browser.newContext(name==='calmTablet'?{viewport:{width:820,height:1180},hasTouch:true,isMobile:true}:['sharpFirst','calmDesktop'].includes(name)?{viewport:{width:1440,height:900}}:{viewport:{width:412,height:915},hasTouch:true,isMobile:true});
  const page=await context.newPage(), requests=[], errors=[];
  page.setDefaultTimeout(9000);
  page.on('request',r=>requests.push(new URL(r.url()).pathname));
  page.on('pageerror',e=>errors.push(e.message));
  // Log every write to the caption, including one that repeats the same text.
  await page.addInitScript(()=>{
    window.captions=[];
    new MutationObserver(list=>{for(const m of list){
      const el=m.target.nodeType===1?m.target:m.target.parentElement;
      if(el?.matches('.swim-status'))captions.push(el.textContent);
    }}).observe(document,{childList:true,subtree:true,characterData:true});
  });
  const area=page.locator('.image-mat'), toggle=page.locator('.swim-toggle');
  const t={page,toggle,play:page.getByRole('button',{name:'Play swim'}),
    async open(media,query='') {
      if(media)await page.emulateMedia(media);
      await page.goto(root+query);
      await page.evaluate(()=>{document.documentElement.style.scrollBehavior='auto';document.querySelector('.image-mat').scrollIntoView({block:'center'});});
    },
    async worker(reply) {await page.unroute('**/worker.js');await page.route('**/worker.js',r=>r.fulfill(reply));},
    async slow(rate,ms) {await page.route('**/worker.js',async r=>r.fulfill(js(slowWorker(await (await r.fetch()).text(),rate,ms))));},
    status:(text,timeout)=>page.waitForFunction(x=>document.querySelector('.swim-status').textContent===x,text,{timeout}),
    captions:()=>page.evaluate(()=>captions),
    // Needs ?test= in the address.
    stats:()=>page.evaluate(()=>({...swimStats})),
    rate:(ms,timeout)=>page.waitForFunction(x=>swimStats.frameMs===x,ms,{timeout}),
    // Make every drawn image really take `ms`. Each paint draws two.
    drawing:ms=>page.addInitScript(ms=>{
      window.drawMs=ms;
      const draw=CanvasRenderingContext2D.prototype.drawImage;
      CanvasRenderingContext2D.prototype.drawImage=function(...a){
        for(const end=performance.now()+window.drawMs;performance.now()<end;);
        return draw.apply(this,a);
      };
    },ms),
    // A pick that was too fast: the caption says so and the button shows the speed in use.
    async slower(from,to) {
      await t.status(from+'× is too fast',9000);
      assert.equal((await page.locator('.swim-speed').innerText()).replace(/\D/g,''),String(to));
    },
    // Start calm, then step up to the fastest speed.
    async top() {
      await t.live('3×');
      for(const next of [6,12]){await page.locator('.swim-speed').tap(); await t.live(next+'×');}
    },
    // Too slow, and within the time allowed.
    async stops(timeout) {
      await t.status(still+'too slow on this device',timeout);
      await t.still('too slow on this device');
    },
    focused:()=>page.evaluate(()=>document.activeElement.textContent),
    // A still explains itself, offers Play only where it can work and shows no dead buttons.
    async still(why,buttons=1) {
      await t.status(still+why);
      assert.equal(await area.locator('canvas').count(),0);
      assert.equal(await page.locator('.swim-zoom,.swim-speed,.engine').count(),0);
      assert.equal(await area.getByRole('button').count(),buttons);
      if(buttons) {
        const box=await t.play.boundingBox();
        assert(box.width>=44 && box.height>=44);
      }
      assert(await area.locator('img').evaluate(i=>i.naturalWidth>0 && !i.hasAttribute('aria-hidden')));
    },
    // Nothing for the swim may be fetched before the visitor asks for it.
    async idleStill(why,buttons=1) {
      await t.still(why,buttons);
      await page.waitForTimeout(1200);
      const early=requests.filter(p=>/scene|worker|swim\.|pond\.webp|heads/.test(p));
      assert.deepEqual(early,[]);
    },
    async live(speed='') {
      await page.waitForFunction(x=>{
        const text=document.querySelector('.swim-status').textContent;
        return /^Live · (1|2|3|4|6|8|12)× speed$/.test(text) && (!x||text==='Live · '+x+' speed') &&
          !!document.querySelector('.image-mat canvas');
      },speed);
      assert.equal(await toggle.textContent(),'Pause swim');
      assert.equal(await toggle.getAttribute('aria-disabled'),null);
      for(const b of await area.getByRole('button').all()) {
        const box=await b.boundingBox();
        assert(box.width>=44 && box.height>=44);
        assert(await b.evaluate(el=>{const r=el.getBoundingClientRect();return el.contains(document.elementFromPoint(r.x+r.width/2,r.y+r.height/2));}));
      }
      assert.equal(await area.getByRole('button').count(),5);
    }
  };
  try {
    await cases[name](t);
    const log=await t.captions();
    assert(log.every((x,i)=>x!==log[i-1]),'Repeated caption: '+log);
    assert.equal(await page.locator('.swim-status').getAttribute('role'),'status');
    assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth-innerWidth),0);
    assert.deepEqual(errors,[]);
    console.log('pass',name,JSON.stringify(log));
  } catch(e) {
    console.log('FAIL',name,JSON.stringify(await t.captions().catch(()=>[])),e.message);
    process.exitCode=1;
  } finally {await context.close();}
}
(async()=>{
  const browser=await chromium.launch({executablePath:process.env.CHROME,args:['--disable-gpu']});
  try {
    const names=process.argv.slice(2);
    for(const name of names.length?names:Object.keys(cases))await run(browser,name);
  } finally {await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1;});

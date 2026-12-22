// Startup, fallback and pacing checks in an emulated phone. Run serve.mjs first.
// PW may point at an installed Playwright and CHROME at an installed browser. Pass case names to run only those.
const {chromium}=require(process.env.PW || 'playwright');
const assert=require('node:assert/strict');
const fs=require('node:fs');
const {slowWorker}=require('./slow-worker.cjs');
const root='http://127.0.0.1:43762/';
const pose=JSON.parse(fs.readFileSync('tools/pond-browser/first-pose.json'));
const js=body=>({contentType:'text/javascript',body});
// A stand-in worker reports a chosen cost for request i without spending it.
const fake=cost=>js('let i=0;onmessage=({data:n})=>{i++;const cost='+cost+
  ';if(cost<0)return postMessage({error:"test"});postMessage({poses:Array.from({length:n},()=>new Float32Array('+
  JSON.stringify(Array.isArray(pose)?pose:pose.pose)+')),cost:n*cost,heap:8388608})}');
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
  async slow22(t) {
    await t.slow(22); await t.open();
    await t.still('too slow on this device');
    await t.play.tap(); await t.live('1×');
  },
  async impossible(t) {
    await t.worker(fake('100')); await t.open();
    await t.still('too slow on this device');
    await t.play.tap(); await t.status('Loading the swim…');
    await t.still('too slow on this device');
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
    await t.still('too slow on this device');
    await t.play.tap(); await t.live('1×');
  },
  // Each paint draws two images. 4 ms each draws less often but keeps swimming.
  // 7 ms each stops the automatic swim; a chosen one keeps going, answers
  // Pause, and stops at 15 ms each.
  async playFrames(t) {
    await t.page.addInitScript(()=>{
      window.drawMs=4;
      const draw=CanvasRenderingContext2D.prototype.drawImage;
      CanvasRenderingContext2D.prototype.drawImage=function(...a){
        for(const end=performance.now()+window.drawMs;performance.now()<end;);
        return draw.apply(this,a);
      };
    });
    await t.worker(fake('.3')); await t.open(); await t.live();
    await t.page.waitForTimeout(8000); await t.live();
    await t.page.evaluate(()=>{window.drawMs=7;});
    await t.still('too slow on this device');
    await t.play.tap(); await t.live();
    await t.page.waitForTimeout(8000); await t.live();
    await t.toggle.tap(); await t.status('Swim paused',500);
    await t.toggle.tap(); await t.live();
    await t.page.evaluate(()=>{window.drawMs=15;});
    await t.still('too slow on this device');
  },
  // Brief trouble is not a slow device: a slow first second, one very slow
  // step, one late reply and a burst of late frames must all keep swimming.
  async briefTrouble(t) {
    await t.worker(fake('i<=11?30:i===40?400:.5')); await t.open(); await t.live();
    await t.page.waitForTimeout(3000); await t.live();
    await t.worker(js((await fake('.5')).body.replace('i++;','i++;if(i===40)for(const end=performance.now()+1200;performance.now()<end;);')));
    await t.open(); await t.live(); await t.page.waitForTimeout(4000); await t.live();
    await t.page.evaluate(()=>{const begun=performance.now();
      const id=setInterval(()=>{const now=performance.now();if(now-begun>1500)clearInterval(id);
        else for(const end=now+75;performance.now()<end;);},80);});
    await t.page.waitForTimeout(4000); await t.live();
  },
  async download(t) {
    await t.page.route('**/swim.wasm',r=>r.abort()); await t.open();
    await t.still('the swim couldn’t load');
    await t.page.unroute('**/swim.wasm');
    await t.play.tap(); await t.live();
  },
  async module(t) {
    await t.page.route('**/scene.js',r=>r.abort()); await t.open();
    await t.still('the swim couldn’t load');
    await t.page.unroute('**/scene.js');
    await t.play.tap(); await t.live();
  },
  async late(t) {
    await t.page.route('**/swim.wasm',async r=>{await new Promise(f=>setTimeout(f,5000));await r.continue();});
    await t.open();
    await t.status('Loading the swim…',600);
    await t.live();
  },
  async limits(t) {
    for(const [cost,speed] of [[.6,12],[.61,8],[1,8],[2,4],[4,2],[6.42,2],[8,2],[8.1,0],['(i===4?30:.5)',12]]) {
      await t.worker(fake(cost)); await t.open();
      if(speed)await t.live(speed+'×'); else await t.still('too slow on this device');
    }
  },
  // Reported milliseconds only. With a 5 ms probe, a single 105 ms step
  // gives exactly 0.9*5+0.1*105 = 15. Hold the boundary, then cross it.
  async automaticFloor(t) {
    await t.worker(fake('i<=11?5:i===12?105:i<=40?15:15.1'));
    await t.open(); await t.live('1×');
    await t.page.waitForTimeout(1600); await t.live('1×');
    await t.still('too slow on this device');
  },
  // Start at 2×, then reproduce the repeated ~12 ms steps seen on the Pixel.
  // A late worker error must still stop the swim and preserve its own reason.
  async floorTransition(t) {
    await t.worker(fake('i<=30?3:i<=86?12:-1'));
    await t.open(); await t.live('2×');
    await t.live('1×'); await t.page.waitForTimeout(2200); await t.live('1×');
    await t.still('the swim stopped');
  },
  async stopped(t) {
    await t.worker(fake('i>90?-1:.3')); await t.open(); await t.live('12×');
    await t.page.locator('.swim-zoom button').nth(2).focus();
    await t.still('the swim stopped');
    assert.equal(await t.focused(),'Play swim');
  },
  async motionOff(t) {
    await t.worker(fake('.3')); await t.open(); await t.live('12×');
    await t.page.emulateMedia({reducedMotion:'reduce'});
    await t.still('reduced motion is on');
  },
  // 3 ms steps, then fast ones: up one level after ten calm seconds, not before.
  async recovery(t) {
    await t.worker(fake('i<40?3:.3')); await t.open(); await t.live('2×');
    const begun=Date.now();
    await t.status('Live · 4× speed',25000);
    assert(Date.now()-begun>9000);
  },
  async fastestRecovery(t) {
    await t.worker(fake('i<50?.9:.3')); await t.open(); await t.live('8×');
    await t.status('Live · 12× speed',18000);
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
  const context=await browser.newContext({viewport:{width:412,height:915},hasTouch:true,isMobile:true});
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
    async open(media) {
      if(media)await page.emulateMedia(media);
      await page.goto(root);
      await page.evaluate(()=>{document.documentElement.style.scrollBehavior='auto';document.querySelector('.image-mat').scrollIntoView({block:'center'});});
    },
    async worker(reply) {await page.unroute('**/worker.js');await page.route('**/worker.js',r=>r.fulfill(reply));},
    async slow(rate) {await page.route('**/worker.js',async r=>r.fulfill(js(slowWorker(await (await r.fetch()).text(),rate))));},
    status:(text,timeout)=>page.waitForFunction(x=>document.querySelector('.swim-status').textContent===x,text,{timeout}),
    captions:()=>page.evaluate(()=>captions),
    focused:()=>page.evaluate(()=>document.activeElement.textContent),
    // A still explains itself, offers Play only where it can work and shows no dead buttons.
    async still(why,buttons=1) {
      await t.status(still+why);
      assert.equal(await area.locator('canvas').count(),0);
      assert.equal(await page.locator('.swim-zoom,.engine').count(),0);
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
        return /^Live · (1|2|4|8|12)× speed$/.test(text) && (!x||text==='Live · '+x+' speed') &&
          !!document.querySelector('.image-mat canvas');
      },speed);
      assert.equal(await toggle.textContent(),'Pause swim');
      assert.equal(await toggle.getAttribute('aria-disabled'),null);
      for(const b of await area.getByRole('button').all()) {
        const box=await b.boundingBox();
        assert(box.width>=44 && box.height>=44);
        assert(await b.evaluate(el=>{const r=el.getBoundingClientRect();return el.contains(document.elementFromPoint(r.x+r.width/2,r.y+r.height/2));}));
      }
      assert.equal(await area.getByRole('button').count(),4);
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

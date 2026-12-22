// Second measurement via OS process counters, avoiding Chromium's coarse idle estimates.
const {chromium}=require(process.env.PW || 'playwright');
const {execFileSync}=require('node:child_process');
const fs=require('node:fs');
const sleep=ms=>new Promise(resolve=>setTimeout(resolve,ms));
(async()=>{
  const browser=await chromium.launch();
  const session=await browser.newBrowserCDPSession();
  const ids=async()=> (await session.send('SystemInfo.getProcessInfo')).processInfo.map(p=>p.id).sort().join(',');
  try {
    const page=await browser.newPage({viewport:{width:1440,height:900}});
    for(const mode of ['still','live']) {
      await page.goto('http://127.0.0.1:43762/?test='+mode);
      await sleep(2500);
      const processes=await ids();
      if(!/^\d+(,\d+)*$/.test(processes))throw Error('Invalid process list');
      const counters=execFileSync('pwsh',['-NoProfile','-NonInteractive','-Command',
        '$p=Get-Process -Id '+processes+'; $t=($p | Measure-Object CPU -Sum).Sum; $watch=[Diagnostics.Stopwatch]::StartNew(); Start-Sleep -Seconds 12; '+
        '$q=Get-Process -Id '+processes+' -ErrorAction Stop; $dt=$watch.Elapsed.TotalSeconds; '+
        '@{seconds=$dt; corePercent=100*(($q|Measure-Object CPU -Sum).Sum-$t)/$dt; workingSetMiB=($q|Measure-Object WorkingSet64 -Sum).Sum/1MB} | ConvertTo-Json'
      ],{encoding:'utf8'});
      const data=JSON.parse(counters);
      data.sameProcesses=processes===await ids();
      data.state=await page.evaluate(()=>window.swimStats.state);
      console.log(mode,data);
      fs.writeFileSync('build/pond-browser/os-'+mode+'.json',JSON.stringify(data));
    }
  } finally {await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1});

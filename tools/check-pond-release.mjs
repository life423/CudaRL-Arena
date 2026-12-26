// Read-only checks. The prototype is deliberately outside the public file list.
import {readFileSync, readdirSync, statSync} from 'node:fs';
import {execFileSync} from 'node:child_process';
import assert from 'node:assert/strict';
const read = path => readFileSync(path,'utf8');
const site='website/dist/';
const html=read(site+'index.html');
const release=JSON.parse(read(site+'release.json'));
const headers=JSON.parse(read(site+'staticwebapp.config.json')).globalHeaders;
assert.match(headers['Content-Security-Policy'],/script-src 'self';/);
assert.match(release.version,/^\d+\.\d+\.\d+(?:-[a-z0-9.]+)?$/);
assert.equal(release.installer,'TadpolePondSetup.exe');
assert.match(release.sha256,/^[a-f0-9]{64}$/);
assert(html.includes('The browser demo is watch-only.') && html.includes('In the Windows app, choose Feed'));
assert(!html.includes('coming soon'));
assert(Number.isSafeInteger(release.bytes) && release.bytes>0);
const root='https://github.com/life423/CudaRL-Arena/releases/download/v'+release.version+'/';
const links=Array.from(html.matchAll(/href="([^"]+\/releases\/download\/[^"]+)"/g),m=>m[1]);
assert.deepEqual(links.sort(),[root+release.installer,root+release.installer,root+'SHA256SUMS.txt'].sort());
assert(html.includes((release.bytes/1e6).toFixed(1)+' MB'));
assert(html.includes('src="assets/pond.png"'));
assert(statSync(site+'assets/pond.png').size>0);
const approved=['app.js','case-study.html','ai.html','pages.css','how-it-learns.html','learn.css','assets/learn-swim.svg','assets/learn-ponds.svg','assets/learn-ponds-tall.svg','uses.html','uses.css','assets/share-uses.png','assets/share-home.png','assets/learn-ponds-card.webp','assets/feed.webp','assets/idea-trading.svg','assets/idea-risk.svg','assets/idea-aerospace.svg','assets/idea-vehicles.svg','assets/idea-energy.svg','assets/idea-datacenters.svg','assets/idea-factories.svg','assets/idea-logistics.svg','assets/idea-security.svg','assets/idea-medical.svg','assets/live-tadpole.webp','assets/poles.svg','assets/track.svg','assets/turn-back.svg','assets/edge-hour.svg','assets/open-hour.svg','assets/first-lessons.webp','assets/first-tadpole.webp','assets/stroke.svg','assets/course.svg','assets/navigation.svg','assets/mark.svg','assets/pond.png','index.html','learning.css',
  'release.json','staticwebapp.config.json','styles.css'];
// Every page ends with the same profile links and names the portfolio in its header and footer.
for(const page of ['index.html','case-study.html','how-it-learns.html','ai.html','uses.html']) {
  const text=read(site+page);
  assert(text.includes('© 2026 Andrew Clark. All rights reserved.'));
  assert.equal(text.split('href="https://drewclark.io"').length,3,page+' links to the portfolio twice');
  assert(text.slice(text.indexOf('<footer')).includes('href="https://drewclark.io"'));
  assert(text.includes('href="https://x.com/andrewgenai" aria-label="Andrew Clark on Twitter (opens in a new tab)"'));
  assert(text.includes('href="https://github.com/life423/CudaRL-Arena" aria-label="CudaRL-Arena source code on GitHub (opens in a new tab)"'));
}
for(const page of ['index.html','case-study.html','how-it-learns.html','ai.html']) assert(read(site+page).includes('<a href="uses.html">'),page+' links to the uses page');
// The section used to live on The AI page, so its old address keeps a pointer.
for(const id of ['uses','training','practice']) assert(read(site+'ai.html').includes('id="'+id+'"'));
// Links that leave the site open a new tab and say so. Links to files on GitHub also name it and carry its icon.
for(const page of ['index.html','case-study.html','how-it-learns.html','ai.html','uses.html']) {
  for(const [link,attributes] of read(site+page).matchAll(/<a\b([^>]*href="https?:[^"]*"[^>]*)>[\s\S]*?<\/a>/g)) {
    if(attributes.includes('/releases/download/')) continue;
    assert(/target="_blank"/.test(attributes) && /rel="[^"]*noopener/.test(attributes) && link.includes('(opens in a new tab)'),page+' needs a new tab for '+link.slice(0,160));
    if(attributes.includes('/blob/')) assert(link.includes('#github-mark') && (link.includes(' on GitHub<span') || link.includes('<code>')),page+' must say this opens GitHub: '+link.slice(0,160));
  }
}
// The extra pages share the header links, load nothing inline and never point at a download directly.
for(const page of ['case-study.html','how-it-learns.html','ai.html','uses.html']) {
  const text=read(site+page);
  assert(html.includes('href="'+page+'"') && text.includes('href="'+page+'" aria-current="page"'));
  assert(!/<style|style="|<script(?! src="app\.js" defer>)/.test(text) && !text.includes('/releases/download/'));
  for(const [,file] of text.matchAll(/(?:src|href)="((?:assets\/)?[\w-]+\.(?:css|js|svg|webp|html))"/g)) assert(approved.includes(file),page+' uses '+file);
}
assert(read(site+'uses.html').includes((release.bytes/1e6).toFixed(1)+' MB'),'The uses page states the current download size');
const files=readdirSync(site,{recursive:true,withFileTypes:true});
for(const file of files) assert(!file.isSymbolicLink());
const names=readdirSync(site,{recursive:true}).filter(p=>statSync(site+p).isFile()).map(p=>p.replaceAll('\\','/'));
assert.deepEqual(names.sort(),approved.sort(),'Review changes to the deployment file list');
console.log('Verified static site and both versioned download links.');
if (process.argv.includes('--candidate')) {
  // A signal for review, never a substitute for the installed upgrade and GPU tests.
  const revision=execFileSync('git',['rev-parse','HEAD'],{encoding:'utf8'}).trim();
  const app=read('tools/pond-food/godot/pond_app.gd');
  const food=read('tools/pond-food/food.h');
  const install=read('tools/pond-food/install-preview.sh');
  const checks=[
    ['Reach-aware food sensing', /reach_distance/.test(food)],
    ['Fresh start and saved sessions', ['Continue my creature','Start fresh','_archive_run()','_latest_session()'].every(k=>app.includes(k))],
    ['Preserve incompatible data',install.includes('run-before-') && !/rm -rf .*food_learner\/run/.test(install)],
    ['CP2-3320 and h2-128', ['preview-chooser-crossing-cp2-3320.bin','preview-motor-heading-h2-128.bin'].every(k=>install.includes(k))]
  ];
  console.log('Candidate',revision);
  for (const [name,pass] of checks) console.log(pass?'OK':'BLOCKED',name);
  if (!checks.every(([,pass])=>pass)) process.exitCode=1;
}

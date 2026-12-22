// Local, offline staging only. Never modifies website/dist, deploys or calls GitHub.
import {readFileSync,writeFileSync,cpSync,mkdirSync,existsSync} from 'node:fs';
import {createHash} from 'node:crypto';
import {join} from 'node:path';
import assert from 'node:assert/strict';
import './check-pond-release.mjs';

const [folder,version,output] = process.argv.slice(2);
assert(folder && version && output,'Pass installer folder, version and new staging directory');
assert.match(version,/^\d+\.\d+\.\d+(?:-[a-z0-9.]+)?$/);
assert(!existsSync(output),'A fresh stage is required');
const source='website/dist';
const {installer,version:old}=JSON.parse(readFileSync(join(source,'release.json')));
const binary=readFileSync(join(folder,installer));
assert.equal(binary.toString('ascii',0,2),'MZ');
const sha256=createHash('sha256').update(binary).digest('hex');
assert.equal(readFileSync(join(folder,'SHA256SUMS.txt'),'utf8').trim(),sha256+'  '+installer);
const mb=(binary.length/1e6).toFixed(1)+' MB';
const note='Swim &amp; Feed &middot; Windows x64 &middot; '+mb+'<br>Live learning requires a compatible NVIDIA GPU.';
// Require the browser build at staging time. The picture is always the first paint.
const wasm=readFileSync('build/pond-browser/swim.wasm');
const functions=new Set(WebAssembly.Module.exports(new WebAssembly.Module(wasm)).map(x=>x.name));
assert(functions.size>0 && readFileSync('build/pond-browser/swim.js','utf8').includes('_begin_swim'));
const html=readFileSync(join(source,'index.html'),'utf8')
  .replace('</head>', '  <link rel="stylesheet" href="swim/preview.css">\n  <script type="module" src="swim/preview.js"></script>\n</head>')
  .replaceAll('/download/v'+old+'/', '/download/v'+version+'/')
  .replace(/id="available-version">.*?<\/p>/,'id="available-version">'+note+'</p>')
  .replace(/<p>The installer below.*?<\/p>/,'<p>Run TadpolePondSetup.exe to install for your Windows account. Open Tadpole Pond from the Start menu. No extraction needed.</p>')
  .replace(/<div class="release-details">.*?<\/div>/,'<div class="release-details"><span class="release-version">Swim &amp; Feed &middot; v'+version+'</span><span>Windows x64 &middot; '+mb+' &middot; Unsigned preview</span></div>')
  .replace('Coming soon in Swim &amp; Feed','Start swimming');
assert(!html.includes(old) && html.split('/download/v'+version+'/').length===5);
mkdirSync(output,{recursive:true});
cpSync(source,output,{recursive:true});
const swim=join(output,'swim');
mkdirSync(swim);
for(const name of ['preview.css','preview.js','worker.js','scene.js'])
  cpSync(join('tools/pond-browser',name),join(swim,name));
for(const name of ['swim.js','swim.wasm'])
  cpSync(join('build/pond-browser',name),join(swim,name));
const configPath=join(output,'staticwebapp.config.json');
const config=JSON.parse(readFileSync(configPath));
const csp=config.globalHeaders['Content-Security-Policy'];
config.globalHeaders['Content-Security-Policy']=csp.replace("script-src 'self';", "script-src 'self' 'wasm-unsafe-eval'; worker-src 'self';");
config.mimeTypes['.wasm']='application/wasm';
writeFileSync(configPath,JSON.stringify(config,null,2)+'\n');
writeFileSync(join(output,'index.html'),html);
writeFileSync(join(output,'release.json'),JSON.stringify({installer,version,bytes:binary.length,sha256},null,2)+'\n');
console.log('Staged',output,version,mb,sha256);

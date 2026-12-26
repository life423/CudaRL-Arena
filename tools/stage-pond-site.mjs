// Local, offline staging only. Never modifies website/dist, deploys or calls GitHub.
import {readFileSync,writeFileSync,cpSync,mkdirSync,existsSync} from 'node:fs';
import {createHash} from 'node:crypto';
import {join} from 'node:path';
import {gzipSync} from 'node:zlib';
import assert from 'node:assert/strict';
import './check-pond-release.mjs';
import {withSwimmer} from './pond-browser/hero.mjs';

const [folder,version,output] = process.argv.slice(2);
assert(folder && version && output,'Pass installer folder, version and new staging directory');
assert.match(version,/^\d+\.\d+\.\d+(?:-[a-z0-9.]+)?$/);
assert(!existsSync(output),'A fresh stage is required');
const source='website/dist';
const {installer,version:old,sha256:releasedHash}=JSON.parse(readFileSync(join(source,'release.json')));
const binary=readFileSync(join(folder,installer));
assert.equal(binary.toString('ascii',0,2),'MZ');
const sha256=createHash('sha256').update(binary).digest('hex');
assert.equal(readFileSync(join(folder,'SHA256SUMS.txt'),'utf8').trim(),sha256+'  '+installer);
if (old===version) assert.equal(sha256,releasedHash,'The installer for this version has changed');
const mb=(binary.length/1e6).toFixed(1)+' MB';
const note='Windows x64 &middot; '+mb+' &middot; Live learning needs an NVIDIA GPU';
// Require the browser build at staging time. The picture is always the first paint.
const wasm=readFileSync('build/pond-browser/swim.wasm');
const functions=new Set(WebAssembly.Module.exports(new WebAssembly.Module(wasm)).map(x=>x.name));
assert(functions.size>0 && readFileSync('build/pond-browser/swim.js','utf8').includes('_begin_swim'));
const html=withSwimmer(readFileSync(join(source,'index.html'),'utf8'),'swim/')
  .replace('https://godotengine.org/license/', 'THIRD-PARTY-NOTICES.txt')
  .replaceAll('/download/v'+old+'/', '/download/v'+version+'/')
  .replace(/id="available-version">.*?<\/p>/,'id="available-version">'+note+'</p>')
  .replace(/<div class="release-details">.*?<\/div>/,'<div class="release-details"><span class="release-version">Swim &amp; Feed &middot; v'+version+'</span><span>Windows x64 &middot; '+mb+' &middot; Unsigned preview</span></div>');
assert(html.includes('class="watch-guide"'));
assert((old===version || !html.includes('/download/v'+old+'/')) && html.split('/download/v'+version+'/').length===4);
// Serve the same Godot license and attribution notices as the Windows build.
const notices=readFileSync(join(folder,'..','payload','THIRD-PARTY-NOTICES.txt'),'utf8');
assert(notices.includes('Godot Engine contributors') && notices.includes('Permission is hereby granted') &&
  notices.includes('Exhaustive licensing information for files in the Godot Engine repository'));
assert(html.includes('href="THIRD-PARTY-NOTICES.txt"'));
mkdirSync(output,{recursive:true});
cpSync(source,output,{recursive:true});
const icons=readFileSync('tools/lucide-license.txt','utf8');
assert(icons.includes('Lucide Icons and Contributors') && icons.includes('Cole Bemis'));
writeFileSync(join(output,'THIRD-PARTY-NOTICES.txt'),notices.trimEnd()+'\n\nLucide icons (Twitter and GitHub icons on the website)\n\n'+icons);
const swim=join(output,'swim');
mkdirSync(swim);
for(const name of ['preview.css','preview.js','controls.js','worker.js','scene.js','engine.js'])
  cpSync(join('tools/pond-browser',name),join(swim,name));
for(const name of ['pond.webp','still.webp','heads.webp'])
  cpSync(join('build/pond-browser/capture',name),join(swim,name));
for(const name of ['swim.js','swim.wasm','pond.wasm','pond.js','pond.pck','pond.audio.worklet.js','pond.audio.position.worklet.js'])
  cpSync(join('build/pond-browser',name),join(swim,name));
// The host sends WebAssembly uncompressed, so publish a zipped copy beside it.
writeFileSync(join(swim,'swim.wasm.gz'),gzipSync(wasm,{level:9}));
const configPath=join(output,'staticwebapp.config.json');
const config=JSON.parse(readFileSync(configPath));
const csp=config.globalHeaders['Content-Security-Policy'];
config.globalHeaders['Content-Security-Policy']=csp.replace("img-src 'self'", "img-src 'self' blob:").replace("script-src 'self';", "script-src 'self' 'wasm-unsafe-eval'; worker-src 'self';");
config.mimeTypes['.txt']='text/plain; charset=utf-8';
config.mimeTypes['.webp']='image/webp';
config.mimeTypes['.pck']='application/octet-stream';
config.mimeTypes['.wasm']='application/wasm';
writeFileSync(configPath,JSON.stringify(config,null,2)+'\n');
writeFileSync(join(output,'index.html'),html);
for(const page of ['case-study.html','how-it-learns.html','ai.html','uses.html']) {
  const text=readFileSync(join(source,page),'utf8').replace('https://godotengine.org/license/','THIRD-PARTY-NOTICES.txt');
  assert(text.includes('href="THIRD-PARTY-NOTICES.txt"'));
  writeFileSync(join(output,page),text);
}
writeFileSync(join(output,'release.json'),JSON.stringify({installer,version,bytes:binary.length,sha256},null,2)+'\n');
console.log('Staged',output,version,mb,sha256);

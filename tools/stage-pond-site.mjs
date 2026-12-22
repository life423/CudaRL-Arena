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
const html=readFileSync(join(source,'index.html'),'utf8')
  .replaceAll('/download/v'+old+'/', '/download/v'+version+'/')
  .replace(/id="available-version">.*?<\/p>/,'id="available-version">'+note+'</p>')
  .replace(/<p>The installer below.*?<\/p>/,'<p>Run TadpolePondSetup.exe to install for your Windows account. Open Tadpole Pond from the Start menu. No extraction needed.</p>')
  .replace(/<div class="release-details">.*?<\/div>/,'<div class="release-details"><span class="release-version">Swim &amp; Feed &middot; v'+version+'</span><span>Windows x64 &middot; '+mb+' &middot; Unsigned preview</span></div>')
  .replace('Coming soon in Swim &amp; Feed','Start swimming');
assert(!html.includes(old) && html.split('/download/v'+version+'/').length===4);
mkdirSync(output,{recursive:true});
cpSync(source,output,{recursive:true});
writeFileSync(join(output,'index.html'),html);
writeFileSync(join(output,'release.json'),JSON.stringify({installer,version,bytes:binary.length,sha256},null,2)+'\n');
console.log('Staged',output,version,mb,sha256);

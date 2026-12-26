// Loopback only. Map the unpublished versioned links to the verified local installer.
import {gzipSync} from 'node:zlib';
import {createServer} from 'node:http';
import {createHash} from 'node:crypto';
import {readFileSync,createReadStream,statSync} from 'node:fs';
import {join,extname} from 'node:path';
import assert from 'node:assert/strict';

const root=process.argv[2];
assert(root,'Pass the folder containing site/ and release/');
const site=join(root,process.argv[3] || 'site-live');
const port=Number(process.argv[4] || 43764);
const read=name=>readFileSync(join(site,name),'utf8');
const meta=JSON.parse(read('release.json'));
assert.equal(meta.installer,'TadpolePondSetup.exe');
const file=join(root,'release',meta.installer);
assert.equal(meta.sha256,createHash('sha256').update(readFileSync(file)).digest('hex'));
const html=read('index.html').replaceAll(
  'https://github.com/life423/CudaRL-Arena/releases/download/v'+meta.version+'/', '/local/');
const headers=JSON.parse(read('staticwebapp.config.json')).globalHeaders;
const mime={'.html':'text/html; charset=utf-8','.txt':'text/plain; charset=utf-8','.webp':'image/webp','.wasm':'application/wasm','.css':'text/css','.js':'text/javascript','.png':'image/png','.svg':'image/svg+xml','.json':'application/json'};
const paths=new Set(['/case-study.html','/ai.html','/pages.css','/how-it-learns.html','/learn.css','/assets/learn-swim.svg','/assets/learn-ponds.svg','/assets/learn-ponds-tall.svg','/uses.html','/uses.css','/assets/share-uses.png','/assets/share-home.png','/assets/learn-ponds-card.webp','/assets/feed.webp','/assets/idea-trading.svg','/assets/idea-risk.svg','/assets/idea-aerospace.svg','/assets/idea-vehicles.svg','/assets/idea-energy.svg','/assets/idea-datacenters.svg','/assets/idea-factories.svg','/assets/idea-logistics.svg','/assets/idea-security.svg','/assets/idea-medical.svg','/assets/live-tadpole.webp','/assets/poles.svg','/assets/track.svg','/assets/turn-back.svg','/assets/edge-hour.svg','/assets/open-hour.svg','/assets/first-lessons.webp','/assets/first-tadpole.webp','/THIRD-PARTY-NOTICES.txt','/styles.css','/learning.css','/app.js','/assets/pond.png','/assets/stroke.svg','/assets/course.svg','/assets/navigation.svg','/assets/mark.svg','/release.json']);
for(const name of ['preview.css','preview.js','controls.js','scene.js','worker.js','engine.js','pond.webp','still.webp','heads.webp','pond.wasm','pond.js','pond.pck','pond.audio.worklet.js','pond.audio.position.worklet.js','swim.js','swim.wasm','swim.wasm.gz'])
  paths.add('/swim/'+name);
// Test negotiated compression locally without relying on a specific CDN.
const engine=gzipSync(readFileSync(join(site,'swim/pond.wasm')),{level:9});
console.log('Godot WASM compressed bytes',engine.length);
createServer((req,res)=>{
  const url=req.url.replace(/\?v=\d+$/,'');
  if(req.headers.host!=='127.0.0.1:'+port||!['GET','HEAD'].includes(req.method)) {res.writeHead(403);return res.end();}
  if(url==='/') {
    res.writeHead(200,{...headers,'Content-Type':'text/html; charset=utf-8'});
    return res.end(html);
  }
  if(url==='/swim/pond.wasm' && /\bgzip\b/.test(req.headers['accept-encoding']||'')) {
    res.writeHead(200,{...headers,'Content-Type':mime['.wasm'],'Content-Length':engine.length,
      'Content-Encoding':'gzip','Vary':'Accept-Encoding'});
    return res.end(engine);
  }
  const attachment=url==='/local/'+meta.installer || url==='/local/SHA256SUMS.txt';
  if(!attachment && !paths.has(url)) {res.writeHead(404);return res.end();}
  const path=attachment?join(root,'release',url.slice(7)):join(site,url);
  if(attachment)res.setHeader('Content-Disposition','attachment; filename="'+url.slice(7)+'"');
  res.writeHead(200,{...headers,'Content-Length':statSync(path).size,
    'Content-Type':mime[extname(path)]||'application/octet-stream'});
  createReadStream(path).pipe(res);
}).listen(port,'127.0.0.1',()=>console.log('Local release review http://127.0.0.1:'+port+'/'));

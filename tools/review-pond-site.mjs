// Loopback only. Map the unpublished versioned links to the verified local installer.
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
const mime={'.wasm':'application/wasm','.css':'text/css','.js':'text/javascript','.png':'image/png','.svg':'image/svg+xml','.json':'application/json'};
const paths=new Set(['/styles.css','/learning.css','/app.js','/assets/pond.png','/assets/mark.svg','/release.json']);
for(const name of ['preview.css','preview.js','scene.js','worker.js','swim.js','swim.wasm'])
  paths.add('/swim/'+name);
createServer((req,res)=>{
  const url=req.url;
  if(req.headers.host!=='127.0.0.1:'+port||!['GET','HEAD'].includes(req.method)) {res.writeHead(403);return res.end();}
  if(url==='/') {
    res.writeHead(200,{...headers,'Content-Type':'text/html; charset=utf-8'});
    return res.end(html);
  }
  const attachment=url==='/local/'+meta.installer || url==='/local/SHA256SUMS.txt';
  if(!attachment && !paths.has(url)) {res.writeHead(404);return res.end();}
  const path=attachment?join(root,'release',url.slice(7)):join(site,url);
  if(attachment)res.setHeader('Content-Disposition','attachment; filename="'+url.slice(7)+'"');
  res.writeHead(200,{...headers,'Content-Length':statSync(path).size,
    'Content-Type':mime[extname(path)]||'application/octet-stream'});
  createReadStream(path).pipe(res);
}).listen(port,'127.0.0.1',()=>console.log('Local release review http://127.0.0.1:'+port+'/'));

// Local-only review host. Never modifies website/dist or serves the checkout.
import {createServer} from 'node:http';
import {readFileSync} from 'node:fs';
import {extname} from 'node:path';
const root = 'website/dist/';
const routes = new Map();
for (const name of ['styles.css','learning.css','app.js','assets/mark.svg','assets/pond.png'])
  routes.set('/'+name, root+name);
for (const name of ['preview.js','scene.js','worker.js','preview.css'])
  routes.set('/'+name,'tools/pond-browser/'+name);
for (const name of ['swim.wasm','swim.js']) routes.set('/'+name,'build/pond-browser/'+name);
const headers = JSON.parse(readFileSync(root+'staticwebapp.config.json')).globalHeaders;
headers['Content-Security-Policy'] = headers['Content-Security-Policy'].replace("script-src 'self'", "script-src 'self' 'wasm-unsafe-eval'");
const types = {'.js':'text/javascript','.css':'text/css','.png':'image/png','.svg':'image/svg+xml','.wasm':'application/wasm'};
createServer((req,res)=>{
  const path = req.url.split('?')[0];
  try {
    if (path === '/') {
      const html = readFileSync(root+'index.html','utf8').replace('</head>',
        '<link rel="stylesheet" href="preview.css"><script type="module" src="preview.js"></script></head>');
      res.writeHead(200,{...headers,'Content-Type':'text/html; charset=utf-8','Cache-Control':'no-store'});
      return res.end(html);
    }
    if (!routes.has(path)) {res.writeHead(404); return res.end();}
    const body=readFileSync(routes.get(path));
    res.writeHead(200,{...headers,'Content-Type':types[extname(path)],'Content-Length':body.length});
    res.end(body);
  } catch {res.writeHead(503); res.end();}
}).listen(43762,'127.0.0.1',()=>console.log('http://127.0.0.1:43762/'));

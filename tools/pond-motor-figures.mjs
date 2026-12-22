// node tools/pond-motor-figures.mjs [--write]
// Use the archived viewer format in flexible-tail-preview/swim_recording.gd.
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {readFileSync, writeFileSync} from 'node:fs';

const readJSON = file => JSON.parse(readFileSync('flexible-tail-preview/'+file, 'utf8'));
const manifest = readJSON('live_data/exploration-deployment.json');
const source = manifest.viewer_files.find(f => f.path.endsWith('/godot_rest.bin'));
const bytes = readFileSync(source.path);
assert.equal(createHash('sha256').update(bytes).digest('hex').toUpperCase(), source.sha256);
assert.equal(manifest.motor_update, 88);
assert.equal(manifest.recorded_study, 'pond-flexible-tail-long-memory-v1');
const stride = 32, last = 22500, step = .08;
assert.equal(bytes.length, (last+1)*stride*4);
assert.equal(last*step, 1800);
function point(frame, offset=28) {
  const at = (frame*stride+offset)*4;
  const p = [bytes.readFloatLE(at), bytes.readFloatLE(at+8)];
  assert(p.every(Number.isFinite));
  return p;
}
const num = n => Math.round(10*n)/10;
const xy = ([x,y]) => num(x)+','+num(y);
const project = (scale, cx, cy) => ([x,y]) => [cx+x*scale, cy+y*scale];
const mint = '#bce6c8', gold = '#ffd18d';
const line = (points, color, width, opacity=1) =>
  '<polyline points="'+points.map(xy).join(' ')+'" stroke="'+color+'" stroke-width="'+width+'" opacity="'+opacity+'"/>';
function dot([x,y], radius, color) {
  return '<circle cx="'+num(x)+'" cy="'+num(y)+'" r="'+radius+'" fill="'+color+'"/>';
}
function swimmer(frame, view, scale) {
  const [x,y] = view(point(frame,0));
  const spine = Array.from({length:7},(_,i)=>view(point(frame,7+3*i)));
  const degrees = num(Math.atan2(y-spine[0][1],x-spine[0][0])*180/Math.PI);
  const body = '<g transform="translate('+xy([x,y])+') rotate('+degrees+') scale('+scale+')">'+
    '<ellipse rx="10" ry="8" fill="url(#skin)"/>'+
    [-5,5].map(d=>dot([6,d],1.7,'#163b33')+dot([6.4,d-.5],.55,'white')).join('')+'</g>';
  return spine.slice(1).map((p,i)=>line([spine[i],p],mint,num(scale*(3-.43*i)))).join('')+body;
}
function route(end, interval, view) {
  assert.equal(end%interval,0);
  return Array.from({length:1+end/interval},(_,i)=>view(point(i*interval)));
}
function figure(name,title,art) {
  const svg = [
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 360 216" fill="none" stroke-linejoin="round" stroke-linecap="round">',
    '<title>'+title+'</title>',
    '<defs><radialGradient id="skin" cx="65%" cy="32%" r="78%"><stop stop-color="#d9f4cd"/><stop offset="1" stop-color="#5caa93"/></radialGradient>',
    '<pattern id="grid" patternUnits="userSpaceOnUse" width="24" height="24"><circle cx="12" cy="12" r=".9" fill="#96beab" opacity=".23"/></pattern></defs>',
    '<rect width="360" height="216" fill="#102f2a"/><rect width="360" height="216" fill="url(#grid)"/>',
    ...art, '</svg>', ''
  ].join('\n');
  const path = 'website/dist/assets/'+name+'.svg';
  if(process.argv.includes('--write')) writeFileSync(path,svg);
  else assert.equal(readFileSync(path,'utf8').replaceAll('\r\n','\n'), svg, path);
  console.log(name, svg.length);
}

// Hold the head center fixed, retaining each sample's actual yaw and tail bend.
const aligned = i => {
  const [x,y] = point(i,0);
  return project(3950,276-3950*x,108-3950*y);
};
const strokes = [];
for(let i=82;i<90;i++) {
  const points = Array.from({length:7},(_,j)=>aligned(i)(point(i,7+3*j)));
  strokes.push(line(points,mint,2,.22+.045*(i-82)),dot(points.at(-1),2.7,gold));
}
figure('stroke','Tail positions over 0.64 seconds, aligned at the head',
  [...strokes,swimmer(90,aligned(90),3.95),dot(aligned(90)(point(90,25)),4,gold)]);

const course = project(535,63,82);
const arc = route(750,5,course);
figure('course','First minute of the recorded swim',[
  line(arc,gold,2.2), dot(arc[0],4,gold),
  ...[0,250,500,750].map(i=>swimmer(i,course,.535))
]);

// Same polar shoreline as pond_landscape.gd, sampled by the viewer's locator.
const pond = readJSON('habitat.json');
const overview = project(151,180,108);
const shore = Array.from({length:121},(_,i)=>{
  const a = 2*Math.PI*i/120;
  const r = 1+.022*Math.sin(3*a+.8)+.014*Math.cos(5*a-.4)+.009*Math.sin(7*a);
  return overview([pond.water_radius_x_m*r*Math.cos(a),pond.water_radius_z_m*r*Math.sin(a)]);
});
const full = route(last,15,overview);
figure('navigation','Thirty minutes in the pond, with the first minute highlighted',[
  line(shore,'#78a394',1.6),line(full,mint,1.2,.72),
  line(route(750,5,overview),gold,2.5),dot(full[0],3.5,gold),dot(full.at(-1),3.5,mint)
]);

// An illustration of one PPO update on made-up chances, never a simulated browser AI.
const fan = document.querySelector('.fan');
if (fan) {
  const before = JSON.parse(fan.dataset.before), picked = Number(fan.dataset.picked);
  const rays = fan.querySelectorAll('.ray');
  const slider = document.querySelector('#outcome');
  // The same wedge as tools/pond-learning-figures.mjs, 15 degrees wide.
  const ray = chance => {
    const r = 34 + 720 * chance, s = Math.sin(Math.PI / 24), c = Math.cos(Math.PI / 24), at = (x, y) => x.toFixed(1) + ' ' + y.toFixed(1);
    return `M${at(-34 * s, -34 * c)}L${at(-r * s, -r * c)}A${at(r, r)} 0 0 1 ${at(r * s, -r * c)}L${at(34 * s, -34 * c)}Z`;
  };
  const percent = chance => Math.round(100 * chance) + '%';
  function judge() {
    const gain = slider.valueAsNumber / 50; // at most 20% either way
    const chance = before[picked] * (1 + gain);
    rays.forEach((p, i) => p.setAttribute('d', ray(i === picked ? chance : before[i] * (1 - chance) / (1 - before[picked]))));
    const words = gain ? (gain > 0 ? 'Better' : 'Worse') + ' than expected, so this choice goes from a ' + percent(before[picked]) + ' chance to ' + percent(chance) + '.'
      : 'Just as expected, so this choice keeps its ' + percent(before[picked]) + ' chance.';
    document.querySelector('#judged').textContent = words;
    slider.setAttribute('aria-valuetext', gain ? (gain > 0 ? 'Better' : 'Worse') + ' than expected' : 'Just as expected');
  }
  slider.addEventListener('input', judge);
  document.querySelector('.judge-control').hidden = false;
  judge();
}

const trace = document.querySelector('[data-trace]');
if (trace) {
  const rows = JSON.parse(trace.dataset.trace);
  const slider = trace.querySelector('input');
  const marker = trace.querySelector('circle');
  const points = trace.querySelector('polyline').points;
  const reading = trace.querySelector('#reading');
  function showRound() {
    const round = slider.valueAsNumber;
    const [weight, eaten, close, stops] = rows[round - 1];
    const point = points.getItem(round - 1);
    marker.setAttribute('cx', point.x);
    marker.setAttribute('cy', point.y);
    trace.querySelector('#weight').textContent = weight.toFixed(2);
    const count = (n, noun) => n + ' ' + noun + (n === 1 ? '' : 's');
    reading.textContent = [
      'Round ' + round, count(eaten, 'pellet'), count(close, 'close call'), count(stops, 'stop')
    ].join(' · ');
    slider.setAttribute('aria-valuetext', 'Round ' + round + ', danger weight ' + weight.toFixed(2));
  }
  slider.addEventListener('input', showRound);
  showRound();
  slider.hidden = false;
  marker.removeAttribute('hidden');
}

const drawer=document.querySelector('#nav-drawer');
const menuButton=document.querySelector('.menu-button');
const mobile=matchMedia('(max-width:50.5em)');
drawer.append(document.querySelector('.header-inner nav').cloneNode(true));
menuButton.addEventListener('click',()=>{
  drawer.showModal();
  menuButton.setAttribute('aria-expanded','true');
});
drawer.addEventListener('close',()=>menuButton.setAttribute('aria-expanded','false'));
drawer.addEventListener('click',event=>{
  const b=drawer.getBoundingClientRect();
  const outside=event.clientX<b.left || event.clientX>b.right || event.clientY<b.top || event.clientY>b.bottom;
  if(event.target.closest('a,button') || outside)drawer.close();
});
mobile.addEventListener('change',()=>{if(!mobile.matches && drawer.open)drawer.close()});

const social=document.querySelector('.social');
if(window.IntersectionObserver)new IntersectionObserver(([entry])=>social.classList.toggle('seen',entry.isIntersecting),{threshold:.5}).observe(social);

const loop=document.querySelector('.loop');
if(loop && window.IntersectionObserver)new IntersectionObserver(([entry])=>loop.classList.toggle('seen',entry.isIntersecting),{threshold:.4}).observe(loop);

// A walkthrough of the native application, never a simulated browser AI.
const learningToggle = document.querySelector('#learning-toggle');
const learningPanel = document.querySelector('#learning-panel');
const stageTabs = [...document.querySelectorAll('[data-stage]')];
const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)');
const stages = [
  {
    "label": "01 / OBSERVE",
    "title": "Can it reach that pellet?",
    "copy": "The swimmer senses its own motion and the nearby bank. In Feed, it also gets information about nearby pellets, including how far above or below its reach they are.",
    "detail": "A pellet directly overhead can look close from above and still be too far away to eat.",
    "active": 0
  },
  {
    "label": "02 / CHOOSE",
    "title": "Which way should it swim?",
    "copy": "Every 0.8 seconds the chooser weighs seven headings at two speeds. The food network adjusts those scores in Feed.",
    "detail": "The bars combine both speeds so you can see the probability of each heading.",
    "active": 1
  },
  {
    "label": "03 / MOVE",
    "title": "How does a turn happen?",
    "copy": "A learned motor adjusts the tail stroke. One joint drives the tail and another bends passively. Water resistance turns the stroke into motion.",
    "detail": "A decision to turn takes time to play out. The swimmer can overshoot a pellet.",
    "active": 2
  },
  {
    "label": "04 / PRACTICE",
    "title": "What makes a good chase?",
    "copy": "Proximal policy optimization (PPO) updates the food network from practice swims. One critic estimates future reward. A second estimates the risk of close calls and stops near the bank.",
    "detail": "When risk runs above the training target, the learner gives caution more weight. It can still make mistakes.",
    "active": 3
  }
];
function selectStage(index, moveFocus = false) {
  const stage = stages[index];
  stageTabs.forEach((tab, i) => {
    tab.setAttribute('aria-selected', String(i === index));
    tab.tabIndex = i === index ? 0 : -1;
  });
  document.querySelector('#learning-stage').setAttribute('aria-labelledby', `learning-tab-${index}`);
  document.querySelector('#stage-label').textContent = stage.label;
  document.querySelector('#stage-title').textContent = stage.title;
  document.querySelector('#stage-copy').textContent = stage.copy;
  document.querySelector('#stage-detail').textContent = stage.detail;
  document.querySelectorAll('[data-flow]').forEach(node => node.classList.toggle('is-active', Number(node.dataset.flow) === stage.active));
  if (moveFocus) stageTabs[index].focus();
}
if (learningToggle && learningPanel) {
  learningToggle.addEventListener('click', () => {
    const open = learningPanel.hidden;
    learningPanel.hidden = !open;
    learningToggle.setAttribute('aria-expanded', String(open));
    if (open && !reducedMotion.matches) {
      learningPanel.animate([{ opacity: 0, transform: 'translateY(8px)' }, { opacity: 1, transform: 'translateY(0)' }], { duration: 180, easing: 'ease-out' });
    }
    if (open) learningPanel.scrollIntoView({ block: 'nearest', behavior: reducedMotion.matches ? 'auto' : 'smooth' });
  });
  stageTabs.forEach((tab, index) => {
    tab.addEventListener('click', () => selectStage(index));
    tab.addEventListener('keydown', event => {
      let next = index;
      if (event.key === 'ArrowRight') next = (index + 1) % stages.length;
      else if (event.key === 'ArrowLeft') next = (index + stages.length - 1) % stages.length;
      else if (event.key === 'Home') next = 0;
      else if (event.key === 'End') next = stages.length - 1;
      else return;
      event.preventDefault();
      selectStage(next, true);
    });
  });
  learningToggle.hidden = false;
  selectStage(0);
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
const mobile=matchMedia('(max-width:700px)');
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

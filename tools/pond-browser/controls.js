// One button steps through the speeds this device can keep up with.
export function speedControl(mat,choose) {
  const el=document.createElement('button'), value=document.createElement('span'), word=document.createElement('span');
  let steps=[];
  el.type='button';
  el.className='swim-speed';
  el.title='Change swim speed';
  word.className='swim-speed-word';
  word.textContent=' speed';
  el.append(value,word);
  mat.append(el);
  return {
    show(speed,most) {
      steps=[...[1,3,6,12].filter(s=>s<most),most];
      value.textContent=speed+'×';
      el.disabled=steps.length<2;
      el.setAttribute('aria-label','Change swim speed. Now '+speed+' times real speed');
      el.onclick=()=>choose(steps.find(s=>s>speed)??steps[0]);
    },
    remove(){el.remove()}
  };
}
// Camera magnification is independent of the simulation clock.
const levels=[1,1.5,2,3,4,6,8];
const reduced=matchMedia('(prefers-reduced-motion: reduce)');
export function zoomControls(mat,paint,initialZoom=1) {
  const group=document.createElement('div');
  group.className='swim-zoom';
  group.setAttribute('role','group');
  group.setAttribute('aria-label','Pond zoom');
  function button(label,mark,click) {
    const el=document.createElement('button');
    el.type='button';
    el.setAttribute('aria-label',label);
    el.title=label;
    el.textContent=mark;
    el.onclick=click;
    group.append(el);
    return el;
  }
  let index=levels.indexOf(initialZoom), scale=initialZoom, animation;
  const out=button('Zoom out','−',()=>change(index-1));
  const reset=button('Show full pond','1×',()=>change(0));
  const into=button('Zoom in','+',()=>change(index+1));
  function update() {
    out.disabled=reset.disabled=index===0;
    into.disabled=index===levels.length-1;
    reset.textContent=levels[index]+'×';
    reset.setAttribute('aria-label','Show full pond. Current zoom '+levels[index]+' times');
  }
  function change(next) {
    if(next===index || next<0 || next>=levels.length)return;
    index=next;
    const prior=scale,start=performance.now();
    update();
    cancelAnimationFrame(animation);
    function ease(now) {
      const t=reduced.matches?1:Math.min(1,Math.max(0,(now-start)/205));
      scale=prior+(levels[index]-prior)*(1-(1-t)**3);
      if(t<1)animation=requestAnimationFrame(ease);
      paint(scale);
    }
    animation=requestAnimationFrame(ease);
  }
  update();
  mat.append(group);
  return ()=>{cancelAnimationFrame(animation);group.remove()};
}

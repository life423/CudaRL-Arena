import json,csv
from pathlib import Path
p=Path(__file__).resolve().parents[3]/Path('assets/research-evidence/pond-flexible-tail-eight-stops-v1')
cases=sorted(json.loads((p/'design.json').read_text())['cases'],key=lambda c:(c['sweep_mm']>0,c['id']))
def get(c):
 rows=list(csv.DictReader((p/c['id']/'geometry.csv').open()))
 return {k:{int(r['step']):r for r in rows if r['source']==k} for k in {r['source'] for r in rows}}
def v(r,k):return float(r[k])
def limiting(r):
 return 'H' if v(r,'head_mm')<=v(r,'tail_mm') else 'T'+r['limiting_link']
def pair(r):return tuple(round(v(r,k),3) for k in ['head_surface_mm','tail_surface_mm'])
def diff(r,a):return tuple(round(v(r,k)-v(a,k),4) for k in ['head_surface_mm','tail_surface_mm'])

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt

assert all(x['ok'] for x in json.loads((p/'run.json').read_text())['receipts'])
cases.sort(key=lambda c:(c['sweep_mm']>0,c['depth'],c['action']))
def detail(rows,name):
 with (p/name).open('w',newline='') as f:
  w=csv.DictWriter(f,rows[0].keys());w.writeheader();w.writerows(rows)
events=[];stops=[]; txt=[]
fig,axes=plt.subplots(2,4,figsize=(13.4,6.3),sharex=True,layout='constrained')
for num,c in enumerate(cases):
 g=get(c);actual=g['actual'];end=max(actual);last=actual[end]
 assert end==c['steps']+1 and v(last,'whole_mm')<=0
 a=c['action'];speed=(6,8,12)[a//5];rate=(a%5-2)*4
 lab=f"{c['depth']} mm {c['name'].split('-')[1]}, {speed} mm/s, {rate:+}°/s"+(' pulse' if c['pulse'] else '')
 ax=axes.flat[num];ax.set_title(lab + f'\nrequest at {0.8*c["tick"]:.1f} s',fontsize=9)
 delta_t=2.4
 for model,color,ls in [('actual','#152f3f','-'),('current','#b24c17','--'),('sweep','#00766e','-')]:
  f=g[model];seq=sorted(k for k in f if end-(delta_t+0.8)*800<=k<=end)
  pts=[((i-end)/800,v(f[i],'tail_surface_mm')) for i in seq]
  if model!='actual':
   terminal=g[model+'_at_stop'][end]
   if seq[-1]!=end:pts.append((0,v(terminal,'tail_surface_mm')))
  ax.plot(*zip(*pts),ls,color=color,lw=1.7,label=model,**({'marker':'o','ms':3} if model=='current' else {}))
  if model=='actual':continue
  shared=sorted((set(f)&set(actual))-{0})
  for part in ('head','tail'):
   key=part+'_surface_mm'
   cross=next(i for i in shared if abs(v(f[i],key)-v(actual[i],key))>=1)
   for criterion,i in [('first comparable sample',shared[0]),('first 1 mm error',cross),('first common 0.8 s sample',640)]:
    pred=f[i];obs=actual[i]
    events.append(dict(case=c['id'],fixture=lab,model=model,part=part,criterion=criterion,time_s=i/800,actual_gap_mm=v(obs,key),forecast_gap_mm=v(pred,key),pred_minus_actual_mm=v(pred,key)-v(obs,key),actual_tail_link=obs['surface_link'] if part=='tail' else '',forecast_tail_link=pred['surface_link'] if part=='tail' else '',actual_certified_part_mm=v(obs,part+'_mm'),forecast_certified_part_mm=v(pred,part+'_mm')))
  hits=[i for i in sorted(f) if v(f[i],'whole_mm')<=0]
  nomination=next((i for i,r in f.items() if r['nominated']=='1'),None)
  adjusted=g[model+'_shape_at_actual_com'][end]
  stops.append(dict(case=c['id'],fixture=lab,model=model,actual_stop_s=end/800,actual_limiting=limiting(last),actual_guard_mm=v(last,'guard_mm'),actual_tail_surface_mm=v(last,'tail_surface_mm'),actual_head_surface_mm=v(last,'head_surface_mm'),actual_tail_proof=last['tail_proof'],reported_forecast_mm=c[model+'_mm'],first_unsafe_projected_s=hits[0]/800 if hits else '',first_unsafe_part=limiting(f[hits[0]]) if hits else '',current_nominated_s=nomination/800 if nomination is not None else '',terminal_estimated_head_surface_mm=v(terminal,'head_surface_mm'),terminal_estimated_tail_surface_mm=v(terminal,'tail_surface_mm'),terminal_estimated_tail_at_actual_com_mm=v(adjusted,'tail_surface_mm')))
 ax.axhline(0,lw=.65,color='#77858b');ax.grid(alpha=.15);ax.spines[['top','right']].set_visible(False)
 ax.set_xlim(-delta_t,.02)
 if num%4==0:ax.set_ylabel('Tail bed gap (mm)')
 if num>=4:ax.set_xlabel('Seconds relative to stop')
fig.legend(*axes.flat[0].get_legend_handles_labels(),loc='outside lower center',ncol=3,frameon=False)
fig.suptitle('Tail clearance in the final 2.4 seconds of each recorded swim',fontsize=14)
fig.savefig(p/'tail-at-stop.png',dpi=145)
detail(events,'first-errors.csv');detail(stops,'stop-comparison.csv')


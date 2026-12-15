import csv
from pathlib import Path
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parent
def rows(path):
    with path.open(newline='',encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))
def save(name, records):
    with (root/name).open('w',newline='') as f:
        w=csv.DictWriter(f,records[0].keys());w.writeheader();w.writerows(records)
fig, ax=plt.subplots(figsize=(8.5,4.1),layout='constrained')
summary=[];gaps=[]
archive=rows(root.parent/'misses.csv')
for name,label,color in [('fresh-72-departure-ccw-t1-s2','72 mm departure','#00736b'),('fresh-80-departure-ccw-t1-s0','80 mm departure','#ba5220'),('fresh-80-parallel-ccw-t1-s0','80 mm parallel','#5453a5')]:
    folder=root/name
    all_path=rows(folder/'path.csv')
    data=[p for p in all_path if p['xz_error_mm']]
    assert len(data)==int(data[-1]['step'])+1 and all_path[-1]['time_s']=='24'
    gap=rows(folder/'clearance.csv')
    original=next(r for r in archive if name.startswith(r['fixture']))
    oldtrace=rows(root.parent/original['trace'])
    bystep={r['step']:r for r in gap}
    for r in oldtrace:
        new=bystep[r['substep']]
        for old,newcol in [('measured_mm','full_state_mm'),('baseline_mm','forecast_mm'),('tail_mm','tail_only_mm')]:
            assert abs(float(r[old])-float(new[newcol]))<0.0001
    t=[float(r['time_s']) for r in data]; e=[float(r['xz_error_mm']) for r in data]
    ax.plot(t,e,label=label,color=color,linewidth=1.3);ax.scatter(t[-1],e[-1],s=22,color=color)
    peak=e.index(max(e))
    rec=dict(swim=label,peak_mm=max(e),peak_s=t[peak],stop_s=t[-1],at_stop_mm=e[-1])
    for sec in [.00125,.8,4,8,12,16,20,22.4]:
        rec[str(sec)+'s_mm']=e[round(sec*800)]
    for threshold in [1,5,10]:
        rec['first_'+str(threshold)+'mm_s']=next((t[i] for i,v in enumerate(e) if v>=threshold),None)
    summary.append(rec)
    grid=[r for r in gap if r['grid']=='1']
    assert all(float(r['full_state_mm'])>0 for r in grid)
    assert float(gap[-1]['full_state_mm'])<=0 and float(gap[-1]['native_guard_mm'])<=0
    for r in [gap[1],bystep['17920'],gap[-1]]:
        gaps.append(dict(swim=label,**r))
    print(rec)
    print(gaps[-2:])
ax.set(xlim=(0,24),ylim=(0,None),xlabel='Time after forecast fork (s)',ylabel='Horizontal COM position error (mm)')
ax.spines[['right','top']].set_visible(False);ax.grid(axis='y',alpha=.2);ax.legend(frameon=False)
fig.savefig(root/'path-error.png',dpi=170)
save('growth.csv',summary);save('state-check.csv',gaps)


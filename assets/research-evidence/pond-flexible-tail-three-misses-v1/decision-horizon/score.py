import csv, math, json
from pathlib import Path
root=Path(__file__).resolve().parent
def rows(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def save(name,items):
    with (root/name).open('w',newline='') as f:
        w=csv.DictWriter(f,items[0].keys());w.writeheader();w.writerows(items)
summary=[]
for f in sorted((root/'prefix').iterdir()):
    ident=f.name
    path=rows(root.parent/'path-growth'/ident/'path.csv')
    last=max(int(x['step']) for x in path if x['xz_error_mm'])
    dec=rows(f/'decisions.csv')
    alternatives=[]
    for folder in (root/'fork').glob(ident+'-*'):
        idx=int(folder.name.split('-')[-1])
        trial=rows(folder/'alternatives.csv')
        assert len({(int(x['action']),int(x['pulse'])) for x in trial})==27
        alternatives.append((idx,trial))
    alternatives.sort();i,trial=alternatives[0]
    assert [j for j,_ in alternatives]==list(range(i,(last-1)//640+1))
    def useful(x):return int(x['fault'])==0 and float(x['avg_speed_mm_s'])>=6
    assert any(map(useful,trial)) and not any(useful(x) for j,rr in alternatives[1:] for x in rr)
    remaining=(last-i*640)/800
    d=next(x for x in dec if int(x['index'])==i and float(x['warning_mm'])<=0)
    h=float(d['horizon_s'])
    assert h>=remaining-.8
    truthrow=next(x for x in trial if (int(x['action']),int(x['pulse']))==((11 if '72-' in ident else 2 if 'parallel' in ident else 1),0))
    assert int(truthrow['steps'])+1==last-i*640
    arc=0
    for k in range(i*640,last):
        u,v=path[k:k+2];arc+=1000*math.hypot(float(v['actual_x_m'])-float(u['actual_x_m']),float(v['actual_z_m'])-float(u['actual_z_m']))
    rank=rows(root/'rank'/ident/'rank.csv')
    bykey={(x['action'],x['pulse']):x for x in rank if float(x['horizon_s'])==h}
    warned=lambda x:float(bykey[x['action'],x['pulse']]['predicted_mm'])<=0
    measured=path[last]; projected=rows(root/'rank'/ident/'original-path.csv')[-1]
    assert int(projected['step_from_fork'])==last
    error=1000*math.hypot(float(measured['actual_x_m'])-float(projected['x_m']),float(measured['actual_z_m'])-float(projected['z_m']))
    bydeadline=[x for x in trial if int(x['fault'])==2 and (int(x['steps'])+1)/800<=h+1e-7]
    after=[x for x in trial if x not in bydeadline]
    rescue=[x for x in trial if useful(x)]
    s=dict(fixture=ident,index=i,elapsed_s=i*.8,clearance_mm=float(d['gap_mm']),speed_mm_s=float(d['speed_mm_s']),remaining_s=remaining,travel_mm=arc,first_warning_horizon_s=h,
      path_error_at_stop_mm=error,safe_24s=len(rescue),safe_unflagged=sum(not warned(x) for x in rescue),due_stops=len(bydeadline),warned_due=sum(map(warned,bydeadline)),others=len(after),warned_others=sum(map(warned,after)),later_branches=sum(len(rr) for _,rr in alternatives[1:]))
    summary.append(s); print(s)
save('decision-results.csv',summary)
archive={(r['fixture'],r['tick'],r['action'],r['pulse']):r for r in rows(root.parent/'branches.csv')}
data=[]
for file in (root/'causal').glob('*/causal.csv'):
    fixture=file.parent.name.removesuffix('-t1-s0')
    for x in rows(file):
        key=(fixture,x['tick'],x['action'],x['pulse']);r=archive[key]
        assert abs(float(x['baseline_mm'])-float(r['baseline_mm']))<.0001
        data.append((key,int(r['fault'])==2,float(r['baseline_mm'])<=0,float(x['persistence_path_mm'])<=0,float(r['path_mm'])<=0))
assert len(data)==len(set(x[0] for x in data))==len(archive)==1944
counts=[]
for suite in ['prior','fresh']:
    group=[r for r in data if r[0][0].startswith(suite+'-')]
    safe=[r for r in group if not r[1]];stops=[r for r in group if r[1]]
    for idx,name in [(4,'oracle'),(3,'decision-time persistence path')]:
        s=dict(suite=suite,source=name,safe=len(safe),base_flags=sum(r[2] for r in safe),cleared=sum(r[2] and not r[idx] for r in safe),new=sum(not r[2] and r[idx] for r in safe),flags=sum(r[idx] for r in safe),stops=len(stops),base_caught=sum(r[2] for r in stops),caught=sum(r[idx] for r in stops),lost=sum(r[2] and not r[idx] for r in stops),gained=sum(not r[2] and r[idx] for r in stops))
        print(s);counts.append(s)
save('false-alarm-results.csv',counts)


import csv
import json
from pathlib import Path
from statistics import mean

base = Path(__file__).resolve().parents[3] / 'assets/research-evidence'
out = base/'pond-flexible-tail-beat-sync-v1'
prior = base/'pond-flexible-tail-orientation-swap-v1'
def read(file):
    with file.open() as f:
        return [{k:float(v) for k,v in r.items()} for r in csv.DictReader(f)]
def write(name,rows):
    with (out/name).open('w',newline='') as f:
        w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)
def avg(rows,fn):
    return sum((y['step']-x['step'])*(fn(y)+fn(x))*.5 for x,y in zip(rows,rows[1:]))/(rows[-1]['step']-rows[0]['step'])
def err(row,key):return row[key]-row['actual_mm']
cases=sorted(json.loads((out/'design.json').read_text())['cases'],key=lambda c:(c['depth'],c['action']))
assert len(cases)==5 and all(r['ok'] for r in json.loads((out/'run.json').read_text())['receipts'])
stats=[];profiles=[]
for c in cases:
    a=read(out/c['id']/'paired.csv');b={r['step']:r for r in read(prior/c['id']/'paired.csv')}
    last=a[-1]
    assert a[0]['beat_start'] and last['step']==c['steps']+1
    for r in a:
        assert abs(b[r['step']]['at_true_com_orientation_mm']-r['clock_mm'])<.001
        assert abs(b[r['step']]['actual_mm']-r['actual_mm'])<.001
    end,=[r['step'] for r in a if r['beat_end']]
    beat=[r for r in a if r['step']<=end]
    links=read(out/c['id']/'links.csv')
    rec=dict(depth=c['depth'],speed=(6,8,12)[c['action']//5],stop_s=last['time_s'],actual_mm=last['actual_mm'],extrapolated=int(last['extrapolated']))
    for key in ['clock_mm','sync_mm']:
        rec[key+'_beat_mae']=avg(beat,lambda r:abs(err(r,key)))
        rec[key+'_stop_error']=err(last,key)
    rec['synchronized_guard_mm']=last['sync_guard_mm']
    stats.append(rec)
    for link in range(6):
        rows=[r for r in links if r['link']==link]
        cycle=[r for r in rows if r['step']<=end]
        profiles.append(dict(depth=c['depth'],speed=rec['speed'],link=link,beat_angle_mae_deg=avg(cycle,lambda r:abs(r['sync_angle_error_deg'])),beat_endpoint_error_mm=avg(cycle,lambda r:r['sync_endpoint_error_mm']),stop_angle_error_deg=rows[-1]['sync_angle_error_deg'],stop_endpoint_error_mm=rows[-1]['sync_endpoint_error_mm'],beat_mean_abs_length_error_mm=avg(cycle,lambda r:abs(r['sync_length_mm']-r['actual_length_mm']))))
write('results.csv',stats);write('bend-profile.csv',profiles)
for r in stats: print(r)
print('per-link MAE angle, position, length',[(i,*(round(mean(r[k] for r in profiles if r['link']==i),2) for k in ['beat_angle_mae_deg','beat_endpoint_error_mm','beat_mean_abs_length_error_mm'])) for i in range(6)])


"""Measure forecast phase against the saved five diagnostic cycles, using only their incoming state for the prediction."""
import csv
import json
import math
from pathlib import Path
from statistics import mean

root=Path(__file__).resolve().parents[3]/'assets/research-evidence'
sync=root/'pond-flexible-tail-beat-sync-v1'
old=root/'pond-flexible-tail-causal-clock-v1'
out=root/'pond-flexible-tail-request-tempo-v1'
def rows(p):
    with p.open() as f: return list(csv.DictReader(f))
fit={(int(r['group']),int(r['pulse']),int(r['bin'])):float(r['hz']) for r in rows(out/'fit.csv') if r['model']=='request'}
n=int((root/'pond-flexible-tail-sweep-v1/qualified/calibration/beat.txt').open().readline().split()[0])
report=[]
for c in json.loads((sync/'design.json').read_text())['cases']:
    def same(r):return int(r['action'])==c['action'] and int(r['tick'])==c['tick'] and int(r['pulse'])==0
    clock,=[r for r in rows(old/('prior-'+c['name'])/'windows.csv') if same(r)]
    shore,=[r for r in rows(out/('prior-'+c['name'])/'windows.csv') if same(r)]
    trace=rows(sync/c['id']/'paired.csv')
    beat_end=next(i for i,r in enumerate(trace) if r['beat_end']=='1');beat=trace[:beat_end+1]
    origin=int(clock['phase_new'])/n;period=float(clock['period_s'])
    bins=(0,4,8,12,24)
    def error(r,updated):
        t=float(r['time_s']);frequency_integral=sum(fit[c['action'],0,i]*max(0,min(t,bins[i+1])-bins[i]) for i in range(4))
        predicted=origin+(frequency_integral if updated else t/period)
        return abs(math.remainder(predicted-float(r['matched_phase']),1))
    def mae(updated):
        return sum((float(y['time_s'])-float(x['time_s']))*.5*(error(x,updated)+error(y,updated)) for x,y in zip(beat,beat[1:]))/(float(beat[-1]['time_s'])-float(beat[0]['time_s']))
    report.append(dict(case=c['id'],depth=c['depth'],speed=(6,8,12)[c['action']//5],clock_phase_mae_cycles=mae(False),tempo_phase_mae_cycles=mae(True),clock_warn=float(shore['clock_mm'])<=0,tempo_warn=float(shore['tempo_mm'])<=0,current_warn=float(shore['current_mm'])<=0))
with (out/'five-phase.csv').open('x',newline='') as f:
    w=csv.DictWriter(f,report[0]);w.writeheader();w.writerows(report)
for r in report:print(r)


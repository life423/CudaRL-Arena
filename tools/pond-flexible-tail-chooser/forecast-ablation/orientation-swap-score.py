"""Paired terminal clearance and time-weighted errors on the last complete native beat."""
import csv
import json
from pathlib import Path
from statistics import mean

root = Path(__file__).resolve().parents[3] / 'assets/research-evidence'
out = root / 'pond-flexible-tail-orientation-swap-v1'
old = root / 'pond-flexible-tail-eight-stops-v1'
with (old/'stop-comparison.csv').open() as f:
    prior = {r['case']: r for r in csv.DictReader(f) if r['model']=='sweep'}
design = json.loads((out/'design.json').read_text())
receipt = json.loads((out/'run.json').read_text())
assert len(receipt['receipts'])==5 and all(r['ok'] for r in receipt['receipts'])
summary = []
for c in design['cases']:
    with (out/c['id']/'paired.csv').open() as f:
        rows=[{k:float(v) for k,v in r.items()} for r in csv.DictReader(f)]
    last=rows[-1]
    start,=[r['step'] for r in rows if r['beat_start']]
    end,=[r['step'] for r in rows if r['beat_end']]
    beat=[r for r in rows if start<=r['step']<=end]
    assert 0.4 <= (end-start)/800 <= 2 and int(last['step'])==c['steps']+1
    for field, archived in [('actual_mm','actual_tail_surface_mm'),('at_true_com_mm','terminal_estimated_tail_at_actual_com_mm'),('at_pred_com_mm','terminal_estimated_tail_surface_mm')]:
        assert abs(last[field]-float(prior[c['id']][archived])) < .001
    def e(r,k):
        return r[k]-r['actual_mm']
    def mae(k):
        return sum(.5*(abs(e(a,k))+abs(e(b,k)))*(b['step']-a['step']) for a,b in zip(beat,beat[1:]))/(end-start)
    s=dict(depth=c['depth'],speed=(6,8,12)[c['action']//5],stop_s=last['t_s'],actual_mm=last['actual_mm'],heading_difference_deg=last['bearing_error_deg'],beat_duration_s=(end-start)/800)
    for prefix in ['at_true_com','at_pred_com']:
        before=prefix+'_mm'
        after=prefix+'_orientation_mm'
        s[prefix+'_error_before_mm']=e(last,before)
        s[prefix+'_error_after_mm']=e(last,after)
        s[prefix+'_abs_error_removed_mm']=abs(e(last,before))-abs(e(last,after))
        s[prefix+'_beat_mae_before']=mae(before)
        s[prefix+'_beat_mae_after']=mae(after)
    s['corrected_guard_at_true_com_mm']=last['corrected_true_guard_mm']
    s['corrected_guard_at_pred_com_mm']=last['corrected_pred_guard_mm']
    summary.append(s)
summary.sort(key=lambda s:(s['depth'],s['speed']))
with (out/'results.csv').open('w',newline='') as f:
    writer=csv.DictWriter(f,summary[0].keys());writer.writeheader();writer.writerows(summary)
for r in summary: print(' '.join(str(round(v,3)) for v in r.values()))
print('means', {k:round(mean(r[k] for r in summary),4) for k in summary[0] if 'error' in k or 'mae' in k})


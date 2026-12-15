import csv
import json
from pathlib import Path

out = Path(__file__).resolve().parent
def rows(file):
    with file.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))
summary = []
for folder in sorted(out.glob('fresh*'), key=lambda f: ('parallel' not in f.name, f.name)):
    receipt = json.loads((folder/'receipt.json').read_text())
    idx = int(receipt['env']['INDEX'])
    drive = rows(folder/'actions.csv')
    prefix = rows(out.parent/'decision-horizon'/'prefix'/folder.name/'decisions.csv')
    old = next(r for r in prefix if int(r['index']) == idx)
    start = drive[0]
    for k in ['x','z','gap_mm','speed_mm_s']:
        ref = old[k+'_m' if k in ('x','z') else k]
        assert abs(float(start[k])-float(ref)) < 1e-6
    probs = rows(folder/'probabilities.csv')
    inputs = rows(folder/'inputs.csv')
    assert len(drive) == len(inputs) == 30 and len(probs) == 450
    for i,r in enumerate(drive):
        group = probs[i*15:i*15+15]
        assert int(r['decision']) == i and int(r['steps']) == 640 and int(r['fault']) == 0
        assert max(group,key=lambda x:float(x['probability']))['action'] == r['chosen'] == r['applied']
        assert abs(sum(float(x['probability']) for x in group)-1) < 1e-5
        for x in group:
            a = int(x['action'])
            assert float(x['held_input']) == float(inputs[i]['obs'+str(35+a)])
            assert float(x['pulse_input']) == float(inputs[i]['obs'+str(50+a)])
    dist = sum(float(r['travel_mm']) for r in drive)
    summary.append(dict(fixture=folder.name,chooser_decisions=len(drive),duration_s=24,
                        start_clearance_mm=float(start['gap_mm']),min_clearance_mm=min(float(r['interval_min_mm']) for r in drive),
                        near_s=sum(float(r['near_s']) for r in drive),distance_mm=dist,mean_speed_mm_s=dist/24,
                        end_clearance_mm=float(drive[-1]['end_gap_mm']),first_choice=start['chosen'],
                        first_probability=start['applied_probability'],reversal_s=next(r['elapsed_s'] for r in drive if int(r['chosen'])%5<2)))
with (out/'results.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,summary[0]);w.writeheader();w.writerows(summary)
print(summary)


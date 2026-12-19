import csv
from pathlib import Path
root = Path(__file__).resolve().parent
def read(p):
    with p.open(newline='') as f:
        return list(csv.DictReader(f))
data = []
for study, case, control, substitute in [('two','approach_ccw',40,9),('one','parallel_cw',5000,12)]:
    branches = []
    for name in ['natural','changed']:
        d = root / (study+'-'+name) / 'assessment'
        trace = read(d/'traces'/(case+'.csv'))
        decisions = [r for r in trace if r['event']=='decision']
        overrides = []
        for r in decisions:
            expected = max(range(15),key=lambda a:float(r['logit'+str(a)]))
            if expected != int(r['action']):
                overrides.append((int(r['control']),int(r['action'])))
        assert overrides == ([(control,substitute)] if name=='changed' else [])
        cue = next(r for r in decisions if int(r['control'])==control)
        after = next(r for r in decisions if int(r['control'])>control)
        assert int(after['control']) == control+40
        branches.append(([r for r in trace if int(r['control'])<control],cue))
        s = next(r for r in read(d/'cases.csv') if r['case']==case)
        data.append(dict(checkpoint=study,case=case,branch=name,cue_s=cue['time_s'],speed_request=cue['requested_speed_mm_s'],
                         rate_request=cue['requested_course_rate_deg_s'],handback_s=after['time_s'],finish_s=s['simulated_s'],
                         fault=s['fault'],cells=s['unique_cells'],min_native_mm=s['min_clearance_mm'],stall_s=int(s['max_stall_controls'])*.02))
    assert branches[0][0] == branches[1][0]
    for k in ['x_m','y_m','z_m','clearance_bound_mm','rolling_speed_mm_s',*('logit'+str(i) for i in range(15))]:
        assert branches[0][1][k] == branches[1][1][k]
for name,sub in [('two-natural','baseline'),('two-changed','speed/assessment')]:
    f=Path('traces/approach_ccw.csv')
    assert (root/name/'assessment'/f).read_bytes()==(root.parent/'pond-flexible-tail-step-two-bank-diagnostic-v1/physical/step-2'/sub/f).read_bytes()
with (root/'results.csv').open('w',newline='') as f:
    writer=csv.DictWriter(f,data[0]);writer.writeheader();writer.writerows(data)


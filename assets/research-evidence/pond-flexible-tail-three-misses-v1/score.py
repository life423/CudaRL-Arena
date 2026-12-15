"""Reconcile every branch against its archived native outcome before counting."""
import csv
import json
from pathlib import Path

out = Path(__file__).resolve().parent
archive = out.parent / 'pond-flexible-tail-request-tempo-v1'

def read_json(file):
    return json.loads(file.read_text(encoding='utf-8-sig'))

def rows(file):
    with file.open(encoding='utf-8-sig', newline='') as reader:
        return list(csv.DictReader(reader))

def write_csv(name, data):
    with (out / name).open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=data[0].keys())
        writer.writeheader()
        writer.writerows(data)

design = read_json(archive / 'shore-design.json')['cases']
original = {r['id']: r for r in read_json(archive / 'shore-run.json')['receipts']}
sliced = read_json(archive / 'slices/run.json')['receipts']
models = ['baseline','path','orientation','tail']
frame = ['frame_base_mm','frame_path_mm','frame_orientation_mm','frame_tail_mm']
data = []
misses = []
seen = set()
for case in design:
    case_id = case['id']
    archives = [archive / case_id / 'windows.csv'] if original[case_id]['ok'] else [
        archive / 'slices' / r['id'] / 'windows.csv' for r in sliced if r['fixture'] == case_id and r['ok']]
    for source in archives:
        for r in rows(source):
            t,a,p = (int(r[k]) for k in ('tick','action','pulse'))
            key = (case_id,t,a,p)
            assert key not in seen
            seen.add(key)
            folder = out / 'branches' / f'{case_id}-t{t}-s{a//5}'
            file = folder / f'{a}-{p}.csv'
            b, = rows(file)
            assert all(int(b[k]) == int(r[k]) for k in ('tick','action','pulse','steps','fault'))
            assert abs(float(r['current_mm']) - float(b['baseline_mm'])) < 0.0001
            assert (float(r['current_mm']) <= 0) == (float(b['baseline_mm']) <= 0)
            assert abs(float(b['near_s'])-float(r['near_s'])) < 0.000001
            assert (int(r['fault'])==2) == (float(b['guard_mm'])<=0)
            data.append(dict(fixture=case_id, source=str(source.relative_to(archive)).replace('\\','/'), **b))
            if int(r['fault'])==2 and float(r['current_mm'])>0:
                tracefile = folder / f'{a}-{p}-trace.csv'
                trace = rows(tracefile)
                first = next(s for s in trace if abs(float(s['measured_mm'])-float(s['baseline_mm']))>.001)
                fail = trace[-1]
                assert int(fail['substep'])==int(r['steps'])+1
                misses.append(dict(fixture=case_id,t=t,action=a,pulse=p,first_diff_s=first['t_s'],
                                   first_truth=first['measured_mm'],first_prediction=first['baseline_mm'],
                                   first_rejection_s=fail['t_s'],truth=fail['measured_mm'],
                                   **{k+'_frame':fail[k+'_mm'] for k in models},
                                   **{k+'_window':b[k+'_mm'] for k in models},
                                   trace=tracefile.relative_to(out).as_posix()))
assert len(seen) == 1944
summary=[]
for dataset in ['prior','fresh']:
    subset = [b for b in data if b['fixture'].startswith(dataset+'-')]
    stops = [b for b in subset if int(b['fault'])==2]
    safe = [b for b in subset if int(b['fault'])==0]
    close = [b for b in safe if float(b['near_s'])>=2-1e-8]
    assert [len(subset),len(stops),len(safe),len(close)]==([972,563,409,109] if dataset=='prior' else [972,552,420,126])
    for mode,name in enumerate(models):
        for method in ['24s_nomination','at_critical_frame','baseline_plus_critical_frame']:
            def original_warn(b):
                if method=='at_critical_frame':return float(b[frame[0]])<=0
                return float(b['baseline_mm'])<=0
            def warn(b):
                if method=='24s_nomination':return float(b[name+'_mm'])<=0
                at_frame=float(b[frame[mode]])<=0
                return at_frame or (method=='baseline_plus_critical_frame' and original_warn(b))
            def counts(group):
                return (sum(warn(b) for b in group),sum(warn(b) and not original_warn(b) for b in group),
                        sum(not warn(b) and original_warn(b) for b in group))
            caught,recovered,lost=counts(stops)
            false,new,cleared=counts(safe)
            near_false,new_near,_=counts(close)
            summary.append(dict(dataset=dataset,method=method,substitution=name,swims=len(subset),
                                stops=len(stops),caught=caught,recovered=recovered,lost=lost,
                                safe=len(safe),safe_flagged=false,new_safe_flags=new,cleared_safe_flags=cleared,
                                close=len(close),close_flagged=near_false,new_close_flags=new_near))
write_csv('results.csv',summary)
write_csv('branches.csv',data)
write_csv('misses.csv',misses)
for r in summary:
    if r['method']=='24s_nomination': print(r)


"""Score native open-water measurements; only calibration swims contribute to the frozen forecast."""
import csv
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

out=Path(__file__).resolve().parents[3]/'assets/research-evidence/pond-flexible-tail-request-tempo-v1'
edges=(0,4,8,12,24)
models=('incoming','pooled','speed','rate','request')
def rows(path):
    with path.open() as f:return list(csv.DictReader(f))
def swims(stage):
    design=json.loads((out/f'{stage}-design.json').read_text())
    receipt=json.loads((out/f'{stage}-run.json').read_text())
    if not all(r['ok'] for r in receipt['receipts']):raise RuntimeError(receipt)
    for c in design['cases']:
        folder=out/c['id'];events=defaultdict(list)
        for r in rows(folder/'crossings.csv'):events[int(r['action']),int(r['pulse'])].append(float(r['t_s']))
        data=rows(folder/'swims.csv')
        assert len(data)==len(events)==27
        for r in data:
            a,p=int(r['action']),int(r['pulse']);t=events[a,p]
            if int(r['fault']) or int(r['accepted_steps'])!=19200 or float(r['minimum_guard_mm'])<=20:
                raise ValueError(f"Open-water checks failed: {c['id']}, {a}, {p}: {r}")
            assert len(t)==int(r['crossings']) and len(t)>=3
            yield c,a,p,t,float(r['period_s'])
def bin_id(t):return sum(t>=v for v in edges[1:-1])
def key(model,a,p):
    return (p,{'request':a,'rate':a%5,'speed':a//5,'pooled':0}[model])
def phase(hz,t):return sum(freq*max(0,min(t,end)-start) for start,end,freq in zip(edges,edges[1:],hz))
def write_csv(file,items):
    with file.open('x',newline='') as f:
        w=csv.DictWriter(f,items[0]);w.writeheader();w.writerows(items)
def fit():
    # Equal weighting within each swim and then across starts and requests.
    per_model={m:defaultdict(lambda:[[] for _ in range(4)]) for m in models[1:]}
    for _,a,p,t,_ in swims('cal'):
        groups=[[] for _ in range(4)]
        for start,end in zip(t,t[1:]):groups[bin_id((start+end)/2)].append(1/(end-start))
        assert all(groups)
        for m in models[1:]:
            target=per_model[m][key(m,a,p)]
            for k in range(4):target[k].append(mean(groups[k]))
    fitted=[dict(model=m,pulse=p,group=g,bin=k,hz=mean(v),count=len(v)) for m,tab in per_model.items() for (p,g),bins in tab.items() for k,v in enumerate(bins)]
    write_csv(out/'fit.csv',fitted)
    with (out/'frequencies.txt').open('x') as f:
        for a in range(15):
            for p in range(1 if a%5==2 else 2):
                for k,v in enumerate(per_model['request'][p,a]):f.write(f'{a} {p} {k} {mean(v):.15g}\n')
    (out/'fit.sha256').write_text(hashlib.sha256((out/'frequencies.txt').read_bytes()).hexdigest().upper())
def score():
    table=defaultdict(lambda:[None]*4)
    for r in rows(out/'fit.csv'):
        table[r['model'],int(r['pulse']),int(r['group'])][int(r['bin'])]=float(r['hz'])
    scores=[];observed=[]
    for c,a,p,t,incoming in swims('validation'):
        observed.append(dict(fixture=c['id'],action=a,pulse=p,incoming_s=incoming,last_period_s=t[-1]-t[-2],cycles=len(t)-1))
        for m in models:
            hz=[1/incoming]*4 if m=='incoming' else table[(m,*key(m,a,p))]
            differences=[abs((end-start)-1/hz[bin_id((start+end)/2)]) for start,end in zip(t,t[1:])]
            elapsed_errors=[abs(phase(hz,v)-phase(hz,t[0])-i) for i,v in enumerate(t[1:],1)]
            scores.append(dict(fixture=c['id'],action=a,pulse=p,model=m,period_mae_ms=1000*mean(differences),cycles_mae=mean(elapsed_errors),last_cycles_error=elapsed_errors[-1]))
    def group(records):return {m:{k:mean(r[k] for r in records if r['model']==m) for k in ('period_mae_ms','cycles_mae','last_cycles_error')} for m in models}
    all_scores=group(scores);advance=all(all_scores['request'][k]<all_scores[m][k] for k in ('period_mae_ms','cycles_mae') for m in ('incoming','pooled'))
    write_csv(out/'validation-observed.csv',observed);write_csv(out/'validation-errors.csv',scores)
    result=dict(advance=advance,swims=len(observed),all=all_scores,held=group([r for r in scores if not r['pulse']]),pulse=group([r for r in scores if r['pulse']]))
    (out/'open-results.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
if sys.argv[1]=='fit':fit()
elif sys.argv[1]=='score':score()
else:raise ValueError('Specify fit or score')


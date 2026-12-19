import csv
import json
import re
from collections import Counter
from pathlib import Path

out=Path(__file__).resolve().parents[3]/'assets/research-evidence/pond-flexible-tail-causal-clock-v1'
cases=json.loads((out/'design.json').read_text())['cases']
receipt=json.loads((out/'run.json').read_text())
runs={r['id']:r for r in receipt['receipts']}
assert len(cases)==len(runs)==36 and all(r['ok'] for r in runs.values())
summary={};disagreements=[]
for c in cases:
    key=c['id'].split('-')[0];g=summary.setdefault(key,Counter())
    g['fixtures']+=1
    stop,fault=map(int,re.fullmatch(r'prefix_substeps=(\d+) fault=(\d+)\s*',runs[c['id']]['stdout']).groups())
    g['prefix_stops']+=int(fault!=0)
    with (out/c['id']/'windows.csv').open() as f:rows=list(csv.DictReader(f))
    ticks={t for t in [1,3] if t*640<stop or (t*640==stop and fault==0)}
    expected={(t,a,p) for t in ticks for a in range(15) for p in range(1 if a%5==2 else 2)}
    assert expected=={(int(r['tick']),int(r['action']),int(r['pulse'])) for r in rows} and len(rows)==len(expected)
    g['states']+=len(ticks);g['anchored_states']+=len({r['tick'] for r in rows if int(r['anchored'])})
    for r in rows:
        stopped=int(r['fault'])==2;assert int(r['fault']) in (0,2) and ((int(r['steps'])==19200)==(not stopped))
        close=not stopped and float(r['near_s'])>=2-1e-8
        g['windows']+=1;g['stops']+=stopped;g['safe']+=not stopped;g['close']+=close
        warn={m:float(r[m+'_mm'])<=0 for m in ['current','sweep','causal']}
        for m,on in warn.items():
            g[m+'_caught']+=on and stopped;g[m+'_close_false']+=on and close;g[m+'_all_false']+=on and not stopped
        for m in ['current','sweep']:
            g[m+'_lost']+=stopped and warn[m] and not warn['causal'];g[m+'_gained']+=stopped and not warn[m] and warn['causal']
            g[m+'_new_close']+=close and not warn[m] and warn['causal'];g[m+'_cleared_close']+=close and warn[m] and not warn['causal']
        if len(set(warn.values()))>1:
            disagreements.append(dict(fixture=c['id'],tick=r['tick'],action=r['action'],pulse=r['pulse'],stop=stopped,close=close,**warn))
with (out/'disagreements.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,disagreements[0]);w.writeheader();w.writerows(disagreements)
assert [summary['prior'][k] for k in ['windows','stops','close','current_caught','current_close_false','sweep_caught','sweep_close_false']]==[972,563,109,557,5,555,14]
(out/'summary.json').write_text(json.dumps(summary,indent=2))
for key,s in summary.items():print(key,dict(s))


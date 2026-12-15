import csv
import json
import re
from collections import Counter
from pathlib import Path

out=Path(__file__).resolve().parents[3]/'assets/research-evidence/pond-flexible-tail-request-tempo-v1'
design=json.loads((out/'shore-design.json').read_text());receipt=json.loads((out/'shore-run.json').read_text())
runs={r['id']:r for r in receipt['receipts']};assert len(runs)==36
slices={}
if any(not r['ok'] for r in runs.values()):
    sliced=json.loads((out/'slices/run.json').read_text())
    for r in sliced['receipts']:
        assert r['ok'] and not runs[r['fixture']]['ok']
        slices.setdefault(r['fixture'],[]).append(r)
stats={'prior':Counter(),'fresh':Counter()};fixtures=[]
for c in design['cases']:
    id=c['id'];s=Counter()
    parts=[runs[id]] if runs[id]['ok'] else slices[id]
    if not runs[id]['ok']:assert {p['group'] for p in parts}==set(range(5)) and len(parts)==5
    prefix,=set(p['stdout'] for p in parts)
    total,fault=map(int,re.fullmatch(r'prefix_substeps=(\d+) fault=(\d+)\s*',prefix).groups())
    rows=[]
    for part in parts:
        file=out/id/'windows.csv' if runs[id]['ok'] else out/'slices'/part['id']/'windows.csv'
        with file.open() as f:chunk=list(csv.DictReader(f))
        if not runs[id]['ok']:assert all(int(r['action'])//3==part['group'] for r in chunk)
        rows.extend(chunk)
    expected={(t,a,p) for t in [1,3] if t*640<total or (t*640==total and not fault) for a in range(15) for p in range(1 if a%5==2 else 2)}
    assert len(rows)==len(expected) and {(int(r['tick']),int(r['action']),int(r['pulse'])) for r in rows}==expected
    s['prefix_stops']=int(fault!=0);s['fixtures']=1
    for r in rows:
        stop=int(r['fault'])==2;assert int(r['fault']) in (0,2) and ((not stop)==(int(r['steps'])==19200))
        close=not stop and float(r['near_s'])>=2-1e-8
        s['windows']+=1;s['stops']+=stop;s['safe']+=not stop;s['close']+=close
        warn={m:float(r[m+'_mm'])<=0 for m in ('current','clock','tempo')}
        for m,on in warn.items():
            s[m+'_caught']+=on and stop;s[m+'_close_false']+=on and close;s[m+'_all_false']+=on and not stop
        s['lost_current']+=stop and warn['current'] and not warn['tempo']
        s['gained_current']+=stop and warn['tempo'] and not warn['current']
        s['new_close_false']+=close and warn['tempo'] and not warn['current']
        s['cleared_close_false']+=close and not warn['tempo'] and warn['current']
    stats[id.split('-')[0]].update(s);fixtures.append(dict(id=id,**s))
prior=stats['prior']
assert [prior[k] for k in ('windows','stops','close','current_caught','current_close_false','clock_caught','clock_close_false')]==[972,563,109,557,5,556,11]
def passes(s):
    return ((s['tempo_caught']>s['current_caught'] and s['tempo_close_false']<=s['current_close_false']) or
            (s['tempo_close_false']<s['current_close_false'] and s['lost_current']==0))
result=dict(accepted=all(passes(s) for s in stats.values()),sets=stats)
with (out/'shore-by-start.csv').open('x',newline='') as f:
    w=csv.DictWriter(f,fixtures[0]);w.writeheader();w.writerows(fixtures)
(out/'shore-results.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))

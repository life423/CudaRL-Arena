"""Paired counts and individual safety disagreements for the frozen fresh-start study."""
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

root=Path(__file__).resolve().parents[3]
out=root/"assets/research-evidence/pond-flexible-tail-forecast-fresh-v1"
def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))
def read_csv(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))
def write_csv(name, rows, fields):
    with (out/name).open("w",newline="") as f:
        w=csv.DictWriter(f,fields); w.writeheader(); w.writerows(rows)
design=read_json(out/"design.json")
receipt=read_json(out/"run.json")
assert not receipt["errors"] and receipt["bindings_verified"]
groups=defaultdict(Counter)
lost=[]
starts=[]
forecasts_at=set()
stopped_prefixes=[]
coordinates=set()
for case in design["cases"]:
    name=case["name"]
    folder=out/name
    start,=read_csv(folder/"start.csv")
    start["fixture"]=name
    starts.append(start)
    coordinates.add((start["x"],start["z"]))
    info=read_json(folder/"receipt.json")
    end,fault=map(int,re.fullmatch(r"prefix_substeps=(\d+) fault=(\d+)\s*",info["stdout"]).groups())
    if fault:stopped_prefixes.append((name,end/800,fault))
    rows=read_csv(folder/"windows.csv")
    keys={(int(r["tick"]),int(r["action"]),int(r["pulse"])) for r in rows}
    exp={(t,a,p) for t in [1,3,10] if t*640<end or (t*640==end and not fault) for a in range(15) for p in range(1 if a%5==2 else 2)}
    assert keys==exp and len(keys)==len(rows),(name,end,fault,len(rows))
    for row in rows:
        r={k:(float(v) if v else None) for k,v in row.items()}
        forecasts_at.add((name,r["tick"]))
        counts=Counter(windows=1)
        if not r["valid"]:counts["unavailable"]+=1
        if r["fault"] not in (0,2):counts["other"]+=1
        if r["fault"]==0:
            assert r["steps"]==19200 and r["min_native_mm"]>0
        if r["fault"]==2:
            assert r["steps"]<19200
        if r["valid"] and r["fault"] in (0,2):
            old=r["current_mm"]<=0
            new=r["body_mm"]<=0
            if r["fault"]:
                counts.update(stops=1,current_caught=int(old),body_caught=int(new),lost=int(old and not new),gained=int(new and not old))
                if old and not new:
                    lost.append(dict(fixture=name,decision_s=r["tick"]*.8,request_mm_s=(6,8,12)[int(r["action"])//5],request_deg_s=4*(int(r["action"])%5-2),sequence="pulse" if r["pulse"] else "held",last_safe_s=r["steps"]/800,**{k:r[k] for k in ("current_mm","body_mm","min_native_mm","endpoint_s","com_error_mm","current_body_err_deg","body_err_deg")}))
            else:
                close=r["near_seconds"]>=2-1e-9
                counts.update(safe=1,current_false=int(old),body_false=int(new),close_safe=int(close),current_close_false=int(close and old),body_close_false=int(close and new),introduced_false=int(new and not old),removed_false=int(old and not new))
        for key in ["all",str(case["depth"]),case["kind"],case["seed"],name]:
            groups[key].update(counts)
assert len(coordinates)==36
fields="windows unavailable other safe current_false body_false stops current_caught body_caught lost gained close_safe current_close_false body_close_false introduced_false removed_false".split()
write_csv("summary.csv",[{"group":k,**{c:v[c] for c in fields}} for k,v in groups.items()],["group",*fields])
write_csv("starts.csv",starts,list(starts[0]))
write_csv("newly-missed.csv",lost,"fixture decision_s request_mm_s request_deg_s sequence last_safe_s current_mm body_mm min_native_mm endpoint_s com_error_mm current_body_err_deg body_err_deg".split())
all_counts=groups["all"]
by_start=[groups[c["name"]]["current_false"]-groups[c["name"]]["body_false"] for c in design["cases"]]
improved=sum(n>0 for n in by_start)
regressed=sum(n<0 for n in by_start)
advance=all_counts["body_false"]<all_counts["current_false"] and improved>=2 and not lost and not all_counts["other"] and not all_counts["unavailable"]
report={"fixtures":len(starts),"decision_states":len(forecasts_at),"counts":dict(all_counts),"improved_starts":improved,"worsened_starts":regressed,"tied_starts":36-improved-regressed,"prefix_stops":stopped_prefixes,"advance":advance,"wall_s":receipt["wall_s"]}
(out/"decision.json").write_text(json.dumps(report,indent=2)+"\n")
print(json.dumps(report))


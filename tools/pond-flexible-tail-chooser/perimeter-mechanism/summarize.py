"""Offline plots and paired statistics on completed native replays."""
from pathlib import Path
import csv
from collections import defaultdict
from statistics import mean, stdev
from math import hypot
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[3]
base = root / "assets/research-evidence"
out = base / "pond-flexible-tail-perimeter-mechanism-v1"
old = base / "pond-flexible-tail-perimeter-trace-v1"

def read(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))

def numbers(path):
    return [{k: float(v) for k,v in r.items()} for r in read(path)]

def series(rows, key):
    return [r[key] for r in rows]

trace = numbers(out / "forecast.csv")
forks = defaultdict(list)
for r in numbers(out / "speed.csv"):
    forks[r["start"], r["first"]].append(r)
archive = {round(float(r["time_s"]), 2): r for r in read(base / "pond-flexible-tail-independent-speed-rate-v1/80/baseline/traces/approach_ccw.csv")}
reference = forks[72,10]
err = max(1000*hypot(r["x"]-float(archive[r["time"]]["x_m"]),r["z"]-float(archive[r["time"]]["z_m"])) for r in reference)
assert err < .001
assert len(forks)==12 and all(rows[-1]["time"]==120 and all(r["fault"]==0 and r["qualified_mm"]>0 for r in rows) for rows in forks.values())
for start, tick, mode in [(79.2,99,2),(80.8,101,1)]:
    matched = next(r for r in numbers(old/f"fork-{tick}.csv") if r["mode"]==mode)
    rr = [r for r in trace if r["start"]==start]
    assert len(rr)==31 and matched["fault"]==0
    assert abs(min(series(rr,"interval_bound_mm"))-matched["min_bound_mm"])<1e-7
    assert sum(r["selected"] for r in rr)==1
print("Largest reference COM difference (mm)",err)

with (out/"credit-comparison.csv").open("w",newline="") as f:
    writer = csv.writer(f)
    writer.writerow(("start","component","reference_mean","alternative_mean","paired_difference","lower_95","upper_95","positive_pairs"))
    for tick,alt in [(64,14),(90,9)]:
        groups = defaultdict(list)
        for r in numbers(old/f"credit-{tick}.csv"):
            groups[r["first"],r["rep"]].append(r)
        values=defaultdict(list)
        for rep in range(16):
            for action in [10,alt]:
                rows=groups[action,rep]
                sums={k:sum(.994**r["t"]*r[k] for r in rows) for k in ("transport","visit","regional","stall","stop","reward")}
                sums["GAE"]=sum((.994*.98)**r["t"]*(r["reward"]+.994*r["Vnext"]-r["V"]) for r in rows)
                sums["trace_weighted_reward"]=sum((.994*.98)**r["t"]*r["reward"] for r in rows)
                sums["critic_part_of_GAE"]=sums["GAE"]-sums["trace_weighted_reward"]
                sums["stopped"]=int(rows[-1]["fault"]!=0)
                for k,v in sums.items():
                    values[action,k].append(v)
        for k in sums:
            ref,other=values[10,k],values[alt,k]
            diff=[y-x for x,y in zip(ref,other)]
            m=mean(diff)
            half=2.13145*stdev(diff)/4
            writer.writerow((tick*.8,k,mean(ref),mean(other),m,m-half,m+half,sum(v>0 for v in diff)))

green="#006e64"
orange="#b94f22"
ink="#243438"
plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,"axes.labelcolor":ink,"text.color":ink,"axes.titlecolor":ink,"xtick.color":ink,"ytick.color":ink,"savefig.facecolor":"white"})
fig,axs=plt.subplots(2,2,figsize=(10.6,6.4),layout="constrained",gridspec_kw={"height_ratios":[1.2,1]})
for i,(start,title) in enumerate([(79.2,"79.2 s   •   Turn once, then hold heading"),(80.8,"80.8 s   •   Keep requesting +4°/s")]):
    rr=[r for r in trace if r["start"]==start]
    ax=axs[0,i]
    ax.axhline(0,color="#747c7d",linewidth=.8)
    for k,color,label,ls in [("observed_mm",green,"Native replay","-"),("predicted_mm",orange,"Forecast pose","--")]:
        ax.plot(series(rr,"horizon"),series(rr,k),color=color,label=label,lw=2,ls=ls)
    point=next(r for r in rr if r["selected"])
    ax.scatter(point["horizon"],point["predicted_mm"],color=orange,zorder=5,clip_on=False)
    ax.set(xlabel="Seconds after request",ylabel="Certified endpoint clearance (mm)",title=title,xlim=(0,24),ylim=(-90,80),xticks=[0,4,8,12,16,20,24])
    ax.legend(frameon=False,loc="lower left")
gs=axs[1,0].get_gridspec()
for a in axs[1]:a.remove()
ax=fig.add_subplot(gs[1,:])
for a,label,color,ls in [(10,"Original request",green,"-"),(9,"One alternative request at 72 s",orange,"--")]:
    rr=[r for r in forks[72,a] if r["time"]<=94]
    ax.plot(series(rr,"time"),series(rr,"rolling_speed"),color=color,lw=1.7,ls=ls,label=label)
ax.axhline(6,color="#536060",ls=":",lw=1.2,label="6 mm/s useful-speed threshold")
ax.set(xlabel="Seconds after spawn",ylabel="Whole-body speed (mm/s)",title="The effect of a single 0.8-second request on the later slowdown",xlim=(72,94))
ax.legend(frameon=False,ncol=3,loc="upper left",fontsize=9)
for a in fig.axes:a.grid(axis="y",color="#c8d0cf",lw=.5,alpha=.65)
fig.savefig(out/"replay-diagnostics.png",dpi=150)


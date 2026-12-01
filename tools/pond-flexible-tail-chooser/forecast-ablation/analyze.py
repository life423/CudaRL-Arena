"""Read completed replay receipts, score forecasts, and plot native X/Z data."""
from pathlib import Path
import csv, json, math, collections
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

root=Path(__file__).resolve().parents[3]
out=root/"assets/research-evidence/pond-flexible-tail-forecast-ablation-v1"
def read(p):
    with p.open(encoding="utf-8-sig") as f: return list(csv.DictReader(f))
models=["current_mm","body_mm","persistence_mm","both_mm"]
names=["Current","Body orientation","Turn persistence","Combined"]
rows=[]
for path in sorted(out.glob("*/windows.csv")):
    if path.parent.name=="80-ccw":continue
    receipt=json.loads((path.parent/"run.json").read_text())
    prefix=read(path.parent/"prefix.csv")
    data=read(path)
    assert len(data)==27*sum(int(r["observed"]) for r in prefix)
    assert len({(r["tick"],r["action"],r["pulse"]) for r in data})==len(data)
    for r in data:
        assert int(r["fault"]) or (int(r["accepted_substeps"])==19200 and float(r["min_guard_mm"])>0)
    rows.extend(data)
assert len(set(r["fixture"] for r in rows))==5
def summary(group,col):
    valid=[r for r in group if r["valid"]=="1" and r["fault"] in ("0","2")]
    safe=[r for r in valid if r["fault"]=="0"]
    stopped=[r for r in valid if r["fault"]=="2"]
    near=[r for r in safe if float(r["near_seconds"])>=2-1e-9]
    warn=lambda r,key:float(r[key])<=0
    return dict(total=len(group),unavailable=sum(r["valid"]=="0" for r in group),other_faults=sum(r["fault"] not in ("0","2") for r in group),safe=len(safe),false_warnings=sum(warn(r,col) for r in safe),stops=len(stopped),caught=sum(warn(r,col) for r in stopped),missed=sum(not warn(r,col) for r in stopped),lost_existing=sum(warn(r,models[0]) and not warn(r,col) for r in stopped),new_catches=sum(not warn(r,models[0]) and warn(r,col) for r in stopped),safe_close=len(near),false_close=sum(warn(r,col) for r in near))
groups={"all":rows}
for k in sorted(set(r["fixture"] for r in rows)):groups[k]=[r for r in rows if r["fixture"]==k]
for k,v in [("held","0"),("pulse","1")]:groups[k]=[r for r in rows if r["pulse"]==v]
with (out/"summary.csv").open("w",newline="") as f:
    writer=csv.DictWriter(f,fieldnames=["group","model",*summary(rows,models[0])])
    writer.writeheader()
    for key,group in groups.items():
        for col,label in zip(models,names):
            stats=summary(group,col)
            writer.writerow(dict(group=key,model=label,**stats))
            if key=="all":print(label,stats)
paths=read(out/"80-ccw/paths.csv")
def line(m):
    return [r for r in paths if r["tick"]=="101" and int(r["model"])==m]
def coord(rs,k):return [1000*float(r[k]) for r in rs]
coast=read(root/"assets/research-evidence/pond-flexible-tail-perimeter-trace-v1/geometry.csv")
sea="#e1f0f1"; shallow="#efeade";land="#d6d1b9";ink="#183338";body="#983e18";course="#005faf"
plt.rcParams.update({"font.size":10,"text.color":ink,"axes.labelcolor":ink,"xtick.color":ink,"ytick.color":ink})
fig,axs=plt.subplots(2,2,figsize=(9.5,8.8),sharey=True,sharex=True)
axes=axs.flatten()
actual=line(-1)
for ax,m,title,color in zip(axes,[-1,0,1,3],["Native replay","Current forecast","Body orientation only","Turn persistence + body orientation"],["#076559","#a6492f","#376b81","#684e89"]):
    rs=line(m)
    ax.set_facecolor(land)
    ax.fill(coord(coast,"x"),coord(coast,"z"),color=shallow,zorder=0)
    ax.fill(coord(coast,"bed80_x"),coord(coast,"bed80_z"),color=sea,edgecolor="#9a9160",lw=1.2,zorder=1)
    if m!=-1: ax.plot(coord(actual,"x"),coord(actual,"z"),":",color="#567d79",lw=1.5,zorder=2)
    ax.plot(coord(rs,"x"),coord(rs,"z"),color=color,lw=2.3,zorder=3)
    ax.scatter(float(rs[0]["x"])*1000,float(rs[0]["z"])*1000,facecolors="white",edgecolors=ink,zorder=5,s=34)
    for t in (8,16,24):
        r=next(r for r in rs if float(r["horizon"])==t)
        x,z=float(r["x"])*1000,float(r["z"])*1000
        ax.plot(x,z,"o",ms=3,color=color,zorder=4)
        for key,c,length,style in [("course_deg",course,30,"-|>"),("body_deg",body,19,"->")]:
            a=math.radians(float(r[key]))
            ax.annotate("",xy=(x+length*math.cos(a),z-length*math.sin(a)),xytext=(x,z),arrowprops=dict(arrowstyle=style,color=c,lw=1.7,shrinkA=0,shrinkB=0,mutation_scale=10),zorder=5)
        ax.annotate(str(t)+" s",(x,z),xytext=(-4,8 if t!=16 else -13),textcoords="offset points",ha="right",fontsize=8)
    ax.set_aspect("equal");ax.set_title(title,loc="left",weight="bold")
    ax.grid(alpha=.17,linewidth=.5)
    for spine in ax.spines.values():spine.set_color("#bdc6c3")
all_lines=actual+line(0)+line(3)
for ax in axes:
    ax.set_xlim(min(coord(all_lines,"x"))-35,max(coord(all_lines,"x"))+40)
    ax.set_ylim(min(coord(all_lines,"z"))-42,max(coord(all_lines,"z"))+48)
for ax in axs[:,0]:ax.set_ylabel("Z (mm)")
for ax in axs[1,:]:ax.set_xlabel("X (mm)")
fig.suptitle("A turn reversal at 80 mm depth",x=.06,ha="left",fontsize=17,weight="bold",y=.98)
fig.text(.06,.925,"Same moving start at 80.8 s  ·  held request of 12 mm/s and +4°/s for 24 seconds",fontsize=10)
legend=[Line2D([0],[0],color=course,marker=">",label="Direction of travel"),Line2D([0],[0],color=body,marker=">",label="Body facing"),Line2D([0],[0],color="#567d79",ls=":",label="Actual route"),Line2D([0],[0],color="#9a9160",label="Bed at 80 mm depth")]
fig.legend(handles=legend,loc="lower center",ncol=4,frameon=False,bbox_to_anchor=(.5,.005))
fig.subplots_adjust(top=.875,bottom=.10,wspace=.12,hspace=.23,left=.085,right=.99)
fig.savefig(out/"turn-reversal.png",dpi=150,bbox_inches="tight")



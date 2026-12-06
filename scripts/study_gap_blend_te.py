"""Dec 1 2026 test: (1) heavier consensus weight when the model is 3+ points BELOW consensus (RB/WR/TE; above is already 100% consensus), (2) TE projection cut (shift, scale, in-season running bias). Neither cleared the 2% rule.
Setup: the 2020-start test set is study_consensus_misses.py with range(2021, 2027) -> range(2020, 2027), last 2026 week 12, OUT consensus_study_2020.parquet:
  sed "s/range(2021, 2027)/range(2020, 2027)/g; s/consensus_study.parquet/consensus_study_2020.parquet/; s/last_wk = 11/last_wk = 12/" scripts/study_consensus_misses.py > /tmp/study_cm.py && PYTHONPATH=src python3 /tmp/study_cm.py build
Then PYTHONPATH=src python3 scripts/study_gap_blend_te.py (expects /tmp/study_cm.py)."""
import sys, importlib.util, numpy as np, pandas as pd
spec=importlib.util.spec_from_file_location("cm","/tmp/study_cm.py"); cm=importlib.util.module_from_spec(spec); spec.loader.exec_module(cm)
TOP=dict(cm.TOP); cm.TOP={k:10_000 for k in TOP}
d=cm.frame("burbs")
d=d[d.position.isin(["RB","WR","TE"])].copy()   # QB final number is already 100% consensus order (weights 1.0/1.0)
# consensus on the model's scale: within season-week-position, players with an ECR get the model's sorted numbers in ECR order
def exp_pts(g):
    g=g.copy(); h=g[g.ecr.notna()]
    vals=np.sort(h["prod"].values)[::-1]; order=h.ecr.rank(method="first").astype(int).values-1
    g.loc[h.index,"cons"]=vals[order]; return g
d["cons"]=np.nan
d=pd.concat([exp_pts(g) for _,g in d.groupby(["season","week","position"])])
d=d[(d.mr<=d.position.map(TOP))|(d.er<=d.position.map(TOP))]
d=d[d.cons.notna()].copy()
W={"RB":(1.0,0.2),"WR":(1.0,0.4),"TE":(1.0,0.0)}
d["gap"]=d["prod"]-d.cons
def blend(d,T=None,wbig=None):
    up=d.position.map({k:v[0] for k,v in W.items()}); dn=d.position.map({k:v[1] for k,v in W.items()})
    w=np.where(d.gap>0,up,dn)
    if T is not None: w=np.where((d.gap<=-T),np.maximum(w,wbig),w)
    return (1-w)*d["prod"]+w*d.cons
d["cur"]=blend(d)
seasons=sorted(d.season.unique())
out=[]
print("rows",len(d), d.groupby("season").size().to_dict())
# ---- Fix 1: heavier consensus weight on big 'model low' gaps (model above already defers 100%)
grid=[(T,w) for T in (2,3,4) for w in (0.4,0.6,0.8,1.0)]
for p in ["RB","WR","TE","ALL"]:
    g=d if p=="ALL" else d[d.position==p]
    preds={gw:blend(g,*gw) for gw in grid}
    loso=pd.Series(index=g.index,dtype=float); picks=[]
    for s in seasons:
        tr=g.season!=s
        best=min(grid,key=lambda gw:(preds[gw][tr]-g.y[tr]).abs().mean()); picks.append(best)
        loso[~tr]=preds[best][~tr]
    m0=(g.cur-g.y).abs(); m1=(loso-g.y).abs(); fixed=(preds[(3,1.0)]-g.y).abs()
    per={s:round(100*(m1[g.season==s].mean()/m0[g.season==s].mean()-1),2) for s in seasons}
    big=g.gap<=-3
    print(f"\nFIX1 {p}: n={len(g)} big-low-gap n={big.sum()} | current {m0.mean():.3f} LOSO {m1.mean():.3f} ({100*(m1.mean()/m0.mean()-1):+.2f}%) | fixed T3 w1.0 {fixed.mean():.3f} ({100*(fixed.mean()/m0.mean()-1):+.2f}%)")
    print("  per-season % change (LOSO):",per," picks:",picks)
    # on the big-gap calls themselves: who was closer
    gb=g[big]; mc=((gb["prod"]-gb.y).abs()<(gb.cons-gb.y).abs())
    print("  big low gaps: model closer",f"{mc.mean():.2f}", {s:(int(big[g.season==s].sum()), round(mc[gb.season==s].mean(),2)) for s in seasons})
# ---- Fix 2: TE cut, applied to the current blended TE number
t=d[d.position=="TE"].copy()
print("\nTE bias (pred - actual) by season: current blend", t.assign(b=t.cur-t.y).groupby("season").b.mean().round(2).to_dict(),
      " consensus", t.assign(b=t.cons-t.y).groupby("season").b.mean().round(2).to_dict(), " median err", (t.cur-t.y).median().round(2))
for kind in ["shift","scale"]:
    loso=pd.Series(index=t.index,dtype=float); picks=[]
    cands=np.arange(0,3.01,0.25) if kind=="shift" else np.arange(0.80,1.001,0.02)
    f=(lambda x,c: x-c) if kind=="shift" else (lambda x,c: x*c)
    for s in seasons:
        tr=t.season!=s
        best=min(cands,key=lambda c:(f(t.cur[tr],c)-t.y[tr]).abs().mean()); picks.append(round(float(best),2))
        loso[~tr]=f(t.cur[~tr],best)
    m0=(t.cur-t.y).abs(); m1=(loso-t.y).abs()
    per={s:round(100*(m1[t.season==s].mean()/m0[t.season==s].mean()-1),2) for s in seasons}
    print(f"FIX2 TE {kind}: n={len(t)} current {m0.mean():.3f} LOSO {m1.mean():.3f} ({100*(m1.mean()/m0.mean()-1):+.2f}%) picks {picks}\n  per season {per}")
# TE start/sit: does a shift change any ordering? (a constant shift cannot; only matters vs RB/WR at FLEX)
# in-season running TE bias correction (uses only earlier weeks of the same season)
t=t.sort_values(["season","week"])
wk=t.assign(e=t.cur-t.y).groupby(["season","week"]).e.agg(["sum","count"]).reset_index()
wk["cs"]=wk.groupby("season")["sum"].cumsum()-wk["sum"]; wk["cn"]=wk.groupby("season")["count"].cumsum()-wk["count"]
wk["run_bias"]=(wk.cs/wk.cn).fillna(0)
t=t.merge(wk[["season","week","run_bias"]],on=["season","week"],how="left")
m0=(t.cur-t.y).abs()
for a in (0.25,0.5,1.0):
    m1=(t.cur-a*t.run_bias-t.y).abs()
    print(f"TE running-bias a={a}: {m1.mean():.3f} vs {m0.mean():.3f} ({100*(m1.mean()/m0.mean()-1):+.2f}%)", {s:round(100*(m1[t.season==s].mean()/m0[t.season==s].mean()-1),2) for s in sorted(t.season.unique())})

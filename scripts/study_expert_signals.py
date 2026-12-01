"""Dec 1 2026: can the live blend learn WHEN to trust FantasyPros over the model? Ideas from the weeks 11-12 expert review
(docs/expert_vs_model_2026wk11_12.md), tested on 2020-2026 history (RB/WR/TE; the live QB number already follows consensus order).
Baseline = the live weekly blend (expert.WEEKLY_W). Each idea is fitted leave-one-season-out and must cut the average miss 2% (rule 5).
  T1 few games: more weight on consensus when the player has <= N games this season (new starters, backups, returns)
  T2 expert disagreement: weight on consensus scaled by FantasyPros' own expert spread (ECR sd relative to rank)
  T3 refit the up/down weights per position on 2020-26
  T4 Vegas on top of the blend (team implied total vs its average, and level)
  T5 recent role (last 3 minus season average) on top of the blend
  T6 everything at once: median regression of the result on the blend, the gap and the signals
Setup: /tmp/study_cm.py = study_consensus_misses.py with 2020 start, 2026 thru week 12, and ECR sd kept (see study_gap_blend_te.py,
plus: sed 's/pl.col("ecr").cast(pl.Float64), /&pl.col("sd").cast(pl.Float64).alias("ecr_sd"), /'), then `build`.
PYTHONPATH=src python3 scripts/study_expert_signals.py"""
import importlib.util
import itertools

import numpy as np
import pandas as pd
import statsmodels.api as sm

spec = importlib.util.spec_from_file_location("cm", "/tmp/study_cm.py"); cm = importlib.util.module_from_spec(spec); spec.loader.exec_module(cm)
TOP = dict(cm.TOP); cm.TOP = {k: 10_000 for k in TOP}
d = cm.frame("burbs")
d = d[d.position.isin(["RB", "WR", "TE"])].copy()


def exp_pts(g):
    g = g.copy(); h = g[g.ecr.notna()]
    vals = np.sort(h["prod"].values)[::-1]; order = h.ecr.rank(method="first").astype(int).values - 1
    g.loc[h.index, "cons"] = vals[order]; return g


d["cons"] = np.nan
d = pd.concat([exp_pts(g) for _, g in d.groupby(["season", "week", "position"])])
d = d[(d.mr <= d.position.map(TOP)) | (d.er <= d.position.map(TOP))]
d = d[d.cons.notna() & d.y.notna()].copy()
W = {"RB": (1.0, 0.2), "WR": (1.0, 0.4), "TE": (1.0, 0.0)}
d["gap"] = d["prod"] - d.cons
d["up"] = d.position.map({k: v[0] for k, v in W.items()}); d["dn"] = d.position.map({k: v[1] for k, v in W.items()})
d["w0"] = np.where(d.gap > 0, d.up, d.dn)
d["cur"] = (1 - d.w0) * d["prod"] + d.w0 * d.cons
d["sdr"] = (d.ecr_sd / d.ecr.clip(lower=1)).fillna(d.ecr_sd.median())  # expert spread relative to rank
d["sdz"] = d.groupby(["season", "week", "position"]).sdr.rank(pct=True)
d["n"] = d.n.fillna(0)
seasons = sorted(d.season.unique())
print("rows", len(d), d.groupby("season").size().to_dict(), "ecr_sd present", round(d.ecr_sd.notna().mean(), 3))
res = []


def report(name, pred, g):
    m0, m1 = (g.cur - g.y).abs(), (pred - g.y).abs()
    per = {s: round(100 * (m1[g.season == s].mean() / m0[g.season == s].mean() - 1), 2) for s in seasons}
    better = sum(v < 0 for v in per.values())
    res.append(dict(test=name, pos=g.position.iloc[0] if g.position.nunique() == 1 else "ALL", n=len(g), current=round(m0.mean(), 3),
                    new=round(m1.mean(), 3), change_pct=round(100 * (m1.mean() / m0.mean() - 1), 2), seasons_better=f"{better}/{len(seasons)}", per_season=per))


def loso_grid(g, fn, grid, name):
    preds = {p: fn(g, p) for p in grid}
    out = pd.Series(index=g.index, dtype=float); picks = []
    for s in seasons:
        tr = g.season != s
        best = min(grid, key=lambda p: (preds[p][tr] - g.y[tr]).abs().mean()); picks.append(best)
        out[~tr] = preds[best][~tr]
    report(name, out, g)
    res[-1]["picks"] = picks
    return out


# diagnostics: where does consensus beat the model historically (same split as the weeks 11-12 table)
d["mc"] = ((d["prod"] - d.y).abs() < (d.cons - d.y).abs()).astype(float)
d["ties"] = (d["prod"] - d.cons).abs() < 0.05
x = d[~d.ties]
print("\nmodel closer than consensus, by games played and gap direction (2020-26, RB/WR/TE)")
print(x.assign(gb=pd.cut(x.n, [-1, 3, 6, 8, 20]), dirn=np.where(x.gap > 0, "model high", "model low"))
      .pivot_table(index="gb", columns="dirn", values="mc", aggfunc=["mean", "size"], observed=True).round(2))
print("\nby expert spread quintile (sd/rank, within week-position)")
print(x.assign(q=pd.cut(x.sdz, [0, .2, .4, .6, .8, 1]), dirn=np.where(x.gap > 0, "model high", "model low"))
      .pivot_table(index="q", columns="dirn", values="mc", aggfunc=["mean", "size"], observed=True).round(2))
print("\nby gap size")
print(x.assign(gb=pd.cut(x.gap, [-99, -3, -1.5, -0.5, 0.5, 1.5, 3, 99])).groupby(["position", "gb"], observed=True).mc.agg(["mean", "size"]).unstack(0).round(2))
print("\naverage miss: model / consensus / current blend by position")
print(d.groupby("position").apply(lambda g: pd.Series({"model": (g["prod"] - g.y).abs().mean(), "cons": (g.cons - g.y).abs().mean(),
                                                     "cur": (g.cur - g.y).abs().mean(), "50/50": ((g["prod"] + g.cons) / 2 - g.y).abs().mean()})).round(3))

for p in ["RB", "WR", "TE", "ALL"]:
    g = d if p == "ALL" else d[d.position == p]
    # T1 few games: weight on consensus (both directions) at least wF when n <= N
    def t1(g, prm):
        N, wF = prm; w = np.where(g.n <= N, np.maximum(g.w0, wF), g.w0); return (1 - w) * g["prod"] + w * g.cons
    loso_grid(g, t1, [(N, wF) for N in (2, 3, 4, 5, 6, 7) for wF in (0.4, 0.6, 0.8, 1.0)], "T1 few games -> consensus")
    # T2 expert spread: when experts disagree (top sd quantile), move weight toward the model; when they agree, toward consensus
    def t2(g, prm):
        a = prm; w = np.clip(g.w0 + a * (0.5 - g.sdz), 0, 1); return (1 - w) * g["prod"] + w * g.cons
    loso_grid(g, t2, [-0.6, -0.4, -0.2, 0.2, 0.4, 0.6, 0.8, 1.0], "T2 expert spread")
    # T3 refit up/down weights
    def t3(g, prm):
        u, dn = prm; w = np.where(g.gap > 0, u, dn); return (1 - w) * g["prod"] + w * g.cons
    loso_grid(g, t3, list(itertools.product((0.5, 0.7, 0.85, 1.0), (0.0, 0.2, 0.4, 0.6, 0.8))), "T3 refit up/down weights")
    # T4 Vegas on top of blend
    def t4(g, prm):
        a, b = prm; return g.cur + a * g.dimp.fillna(0) + b * g.implvl.fillna(0)
    loso_grid(g, t4, list(itertools.product((0, 0.05, 0.1, 0.15, 0.2), (0, 0.05, 0.1, 0.15))), "T4 Vegas on top")
    # T5 recent role
    def t5(g, prm):
        return g.cur + prm * g.l3dev.fillna(0)
    loso_grid(g, t5, [-0.15, -0.1, -0.05, 0, 0.05, 0.1, 0.15, 0.2], "T5 last-3 form on top")
    # T6 everything: median regression (LOSO)
    g = g.assign(fg=(g.n <= 5).astype(float), gap_fg=lambda z: z.gap * (z.n <= 5), gap_sd=lambda z: z.gap * (z.sdz - 0.5),
                 gap_up=lambda z: z.gap.clip(lower=0), dimp0=g.dimp.fillna(0), lvl0=g.implvl.fillna(0), l30=g.l3dev.fillna(0))
    F = ["cur", "gap", "gap_up", "gap_fg", "gap_sd", "dimp0", "lvl0", "l30", "fg"]
    out = pd.Series(index=g.index, dtype=float)
    for s in seasons:
        tr = g.season != s
        m = sm.QuantReg(g.y[tr], sm.add_constant(g.loc[tr, F])).fit(q=0.5, max_iter=5000)
        out[~tr] = m.predict(sm.add_constant(g.loc[~tr, F], has_constant="add"))
    report("T6 all signals (median regression)", out, g)

r = pd.DataFrame(res)
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 120)
print("\n", r.drop(columns=["per_season"]).to_string(index=False))
print("\nper season % change")
print(r[["test", "pos", "per_season"]].to_string(index=False))

# How much of T6 is plain recalibration (slope/intercept on the blend alone)?
for p in ["RB", "WR", "TE", "ALL"]:
    g = d if p == "ALL" else d[d.position == p]
    out = pd.Series(index=g.index, dtype=float)
    for s in seasons:
        tr = g.season != s
        m = sm.QuantReg(g.y[tr], sm.add_constant(g.loc[tr, ["cur"]])).fit(q=0.5, max_iter=5000)
        out[~tr] = m.predict(sm.add_constant(g.loc[~tr, ["cur"]], has_constant="add"))
    m0, m1 = (g.cur - g.y).abs().mean(), (out - g.y).abs().mean()
    print(f"T6a recalibration only {p}: {m0:.3f} -> {m1:.3f} ({100*(m1/m0-1):+.2f}%)  slope fit on all: "
          f"{sm.QuantReg(g.y, sm.add_constant(g[['cur']])).fit(q=0.5).params.round(3).to_dict()}")

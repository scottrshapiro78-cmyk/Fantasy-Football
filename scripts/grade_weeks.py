"""Multi-week grade: model vs FantasyPros, Footballguys, Yahoo, RotoBaller, on actual Burbs points (Dec 14 2026).
PYTHONPATH=src python3 scripts/grade_weeks.py <out_prefix> [weeks...]     (default 11 12 13 14)

Set = study_multi_expert.load(): frozen weekly snapshot, QB/RB/WR/TE, played (has a stat row), model-only >= 5.
Games not yet played (e.g. Monday night) have no stat row and drop out automatically.

Like with like:
  points  - Model, Live blend (what Wk Proj said that week), 4-expert blend (the rule live since wk14, applied to every week),
            Footballguys and Yahoo in their OWN Burbs points. FantasyPros and RotoBaller publish ranks (RotoBaller points only
            wks 11-12), so in the points table they appear on the model's scale (their order, the model's numbers) and are labelled so.
  ranks   - every source ordered within position; share of same-position pairs put in the right order (ties skipped).
Writes <out_prefix>_summary.csv and <out_prefix>_players.csv.
"""
from __future__ import annotations

import itertools
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "scripts")
sys.argv, _argv = sys.argv[:1], sys.argv  # study_multi_expert reads weeks from argv at import
import study_multi_expert as sme  # noqa: E402

sys.argv = _argv
OUT = sys.argv[1]
WEEKS = [int(x) for x in sys.argv[2:]] or [11, 12, 13, 14]
POS = ["QB", "RB", "WR", "TE"]

SLEEPER = "/mnt/project-files/ff-model/inputs/expert/sleeper_weekly_2026wk{wk}.csv"
# Footballguys writes "Ken Walker III"; the model has "Kenneth Walker III" (known name bug, STATE.md Dec 12)
_raw = sme.raw_sources


def raw_sources(wk):
    out = _raw(wk)
    if "FBG" in out and "kenwalker" in out["FBG"].index and "kennethwalker" not in out["FBG"].index:
        out["FBG"] = pd.concat([out["FBG"], pd.Series({"kennethwalker": out["FBG"]["kenwalker"]})])
    try:  # Sleeper (fifth source, Dec 14): own Burbs points; load() also puts it on the model's scale (blend test only)
        sl = pd.read_csv(SLEEPER.format(wk=wk))
        sl = sl[sl.pos.isin(POS)].assign(k=sl.player.map(sme.norm)).sort_values("pts_burbs", ascending=False).drop_duplicates("k")
        out["SL"] = sl.set_index("k").pts_burbs.astype(float)
    except FileNotFoundError:
        pass
    return out


sme.raw_sources = raw_sources

frames = []
for wk in WEEKS:
    d = sme.load(wk)
    E = sme.expert_avg(d, {p: dict.fromkeys(sme.SRC, 1.0) for p in POS})
    d["blend4"] = sme.combine(d, E, dict.fromkeys(POS, 1.0), dict.fromkeys(POS, 0.75))
    d["exp_avg"] = E
    if "SL_raw" not in d:
        d["SL_raw"] = d["SL"] = np.nan
    E5 = d[["FP", "FBG", "Yahoo", "RB_", "SL"]].mean(axis=1)
    d["blend5"] = sme.combine(d, E5, dict.fromkeys(POS, 1.0), dict.fromkeys(POS, 0.75))
    frames.append(d)
d = pd.concat(frames, ignore_index=True)

LAB = {"model": "Model only", "live": "Live blend (that week)", "blend4": "4-expert blend rule",
       "FBG_raw": "Footballguys (own pts)", "Yahoo_raw": "Yahoo (own pts)",
       "FP": "FantasyPros (rank, model scale)", "RB_": "RotoBaller (rank, model scale)", "exp_avg": "Expert average (model scale)",
       "SL_raw": "Sleeper (own pts)", "blend5": "5-expert blend (test only, not live)"}
rows = []


def add(kind, setname, wk, pos, g, cols):
    for c in cols:
        r = dict(kind=kind, set=setname, week=wk, pos=pos, n=len(g), source=LAB.get(c, c))
        if kind == "points":
            r["mae"] = (g.act - g[c]).abs().mean(); r["bias"] = (g[c] - g.act).mean()
        else:
            ok = n = 0
            for _, gg in g.groupby(["week", "pos"]):
                a = gg.act.values; v = gg[c].values
                for i, j in itertools.combinations(range(len(gg)), 2):
                    if a[i] == a[j] or v[i] == v[j]:
                        continue
                    n += 1; ok += (v[i] > v[j]) == (a[i] > a[j])
            r["pair_pct"] = 100 * ok / n if n else np.nan; r["pairs"] = n; r["correct"] = ok
        rows.append(r)


PTS = ["model", "live", "blend4", "blend5", "FP", "FBG_raw", "RB_", "SL_raw"]
RNK = PTS
for wk in WEEKS + ["all"]:
    w = d if wk == "all" else d[d.week == wk]
    for pos in POS + ["ALL"]:
        g = w if pos == "ALL" else w[w.pos == pos]
        c = g.dropna(subset=["FP", "FBG_raw", "RB_", "SL_raw"])
        add("points", "FP+FBG+RB+SL cover", wk, pos, c, PTS)
        add("ranks", "FP+FBG+RB+SL cover", wk, pos, c, RNK)
        cy = c.dropna(subset=["Yahoo_raw"])
        add("points", "Yahoo subset", wk, pos, cy, PTS + ["Yahoo_raw"])
        add("ranks", "Yahoo subset", wk, pos, cy, RNK + ["Yahoo_raw"])

# disagreement buckets: model vs the expert average (model scale), who was closer
for lab, m in [("model 2+ above experts", d.model - d.exp_avg >= 2), ("model 2+ below experts", d.model - d.exp_avg <= -2)]:
    for pos in POS + ["ALL"]:
        g = d[m] if pos == "ALL" else d[m & (d.pos == pos)]
        if len(g):
            rows.append(dict(kind="edge", set=lab, week="all", pos=pos, n=len(g), source="model closer than expert avg",
                             share=((g.act - g.model).abs() < (g.act - g.exp_avg).abs()).mean()))
s = pd.DataFrame(rows)
s.to_csv(f"{OUT}_summary.csv", index=False)
d.to_csv(f"{OUT}_players.csv", index=False)
pd.set_option("display.width", 250)
for kind, val in [("points", "mae"), ("ranks", "pair_pct")]:
    for st in ["FP+FBG+RB+SL cover", "Yahoo subset"]:
        x = s[(s.kind == kind) & (s.set == st)]
        print(f"\n== {kind} / {st} ==")
        print(x.pivot_table(index=["week", "pos", "n"], columns="source", values=val, sort=False).round(2).to_string())
x = s[(s.kind == "points") & (s.week == "all")]
print("\n== bias (proj - actual), all weeks ==")
print(x[x.set == "Yahoo subset"].pivot_table(index=["pos", "n"], columns="source", values="bias", sort=False).round(2).to_string())
print(s[s.kind == "edge"][["set", "pos", "n", "share"]].round(2).to_string(index=False))

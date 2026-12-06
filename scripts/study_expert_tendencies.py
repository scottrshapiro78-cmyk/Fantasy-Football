"""Dec 1 2026: weeks 11-12 2026, model vs every paid expert source, player by player, to find WHEN the experts beat the model.
Same player set as scripts/expert_scorecard.py (Burbs, frozen Sunday snapshot, played, model pre-blend projection >= 5).
Sources: model (pre-blend, assuming he plays), live blend, FantasyPros (ECR order on the model's scale, as in the live blend),
Footballguys (Burbs-scored points), RotoBaller (full-PPR points), Yahoo (Burbs league projections, Friday pull).
Writes data/processed/expert_tendencies_wk11_12.csv and prints the tables used in docs/expert_vs_model_2026wk11_12.md.
PYTHONPATH=src python3 scripts/study_expert_tendencies.py"""
import glob
import re

import numpy as np
import pandas as pd
import polars as pl

from ffmodel import data
from ffmodel.config import DATA

EX = "/mnt/project-files/ff-model/inputs/expert/"
norm = lambda s: re.sub(r"[^a-z]", "", re.sub(r"\b(jr|sr|ii|iii|iv|v)\b\.?", "", str(s).lower()))
pw = pl.read_parquet(DATA / "processed" / "player_weeks.parquet").filter(pl.col("season") == 2026).to_pandas()
sc = data.schedules([2026]).filter(pl.col("game_type") == "REG").to_pandas()
imp = pd.concat([sc.assign(team=sc.home_team, imp=(sc.total_line + sc.spread_line) / 2, home=1),
                 sc.assign(team=sc.away_team, imp=(sc.total_line - sc.spread_line) / 2, home=0)])[["week", "team", "imp", "home", "total_line"]]


def week(WK):
    t = pd.read_csv(DATA / "tracking" / f"weekly_2026_wk{WK}_burbs.csv")
    t = t[t.pos.isin(["QB", "RB", "WR", "TE"]) & (t.play > 0)].copy()
    t["blend"] = t.proj / (t.play / 100)
    t["model"] = t.blend - t.expert_adj.fillna(0)
    a = pw[pw.week == WK][["player_id", "fpts_burbs"]].rename(columns={"fpts_burbs": "act"})
    t = t.merge(a, on="player_id")
    t = t[t.model >= 5].copy()
    t["k"] = t.player.map(norm)
    t["FP"] = t.consensus
    fbg = pd.concat([pd.read_csv(f) for f in glob.glob(f"{EX}fbg_weekly_2026wk{WK}_*_burbs.csv") if re.search(r"_(qb|rb|wr|te)_", f)])
    t["FBG"] = t.k.map(fbg.assign(k=fbg.Player.map(norm)).drop_duplicates("k").set_index("k").Points)
    r = pd.read_csv(f"{EX}rotoballer_weekly_ppr_2026wk{WK}.csv")
    t["RB"] = t.k.map(r.assign(k=r.Player.map(norm)).drop_duplicates("k").set_index("k").PTS)
    y = pd.read_csv(f"{EX}yahoo_weekly_2026wk{WK}_burbs.csv"); y = y[y.yahoo_pts > 0]
    t["YH"] = t.k.map(y.assign(k=y.player.map(norm)).drop_duplicates("k").set_index("k").yahoo_pts)
    # games played before this week, and pre-week averages
    h = pw[pw.week < WK].groupby("player_id").agg(g=("week", "size"), l1=("fpts_burbs", "last"))
    t = t.merge(h, on="player_id", how="left")
    t["g"] = t.g.fillna(0)
    t = t.merge(imp[imp.week == WK].drop(columns="week"), on="team", how="left")
    t["week"] = WK
    return t


d = pd.concat([week(11), week(12)], ignore_index=True)
X = ["FP", "FBG", "RB"]  # the three that cover nearly everyone
d["EXP"] = d[X].mean(axis=1, skipna=True)
d["EXPmed"] = d[X].median(axis=1, skipna=True)
d["exp_sd"] = d[X].std(axis=1)
d["M+E"] = (d.model + d.EXP) / 2
d["gap"] = d.model - d.EXP
d["role"] = d.last3 - d.sofar
for c in ["model", "blend", "FP", "FBG", "RB", "YH", "EXP", "EXPmed", "M+E"]:
    d[f"e_{c}"] = (d[c] - d.act).abs()
d.to_csv(DATA / "processed" / "expert_tendencies_wk11_12.csv", index=False)
pd.set_option("display.width", 220)

full = d.dropna(subset=X).copy()
print("set: all", len(d), " covered by FP+FBG+RotoBaller", len(full), full.groupby("week").size().to_dict())
S = ["model", "blend", "FP", "FBG", "RB", "EXP", "EXPmed", "M+E"]


def tab(g, by):
    o = g.groupby(by).agg(n=("act", "size"), **{c: (f"e_{c}", "mean") for c in S})
    o.loc["ALL"] = [len(g)] + [g[f"e_{c}"].mean() for c in S]
    return o.round(2)


print("\n== average miss by position, both weeks (same players)\n", tab(full, "pos"))
print("\n== by week\n", tab(full, "week"))
print("\n== bias (projection - actual)\n", full.groupby("pos")[[c for c in S]].apply(lambda g: (g.sub(full.loc[g.index, "act"], axis=0)).mean()).round(2))
yh = full.dropna(subset=["YH"])
print("\n== Yahoo subset", len(yh), yh.groupby("pos")[[f"e_{c}" for c in ["model", "FP", "FBG", "RB", "YH", "EXP"]]].mean().round(2))

# pairwise start/sit accuracy within position-week
def pairs(g, c):
    out = []
    for _, h in g.groupby(["week", "pos"]):
        m, y = h[c].values, h.act.values
        i, j = np.triu_indices(len(h), 1)
        ok = (y[i] != y[j]) & (m[i] != m[j])
        out.append((np.sign(m[i] - m[j]) == np.sign(y[i] - y[j]))[ok])
    x = np.concatenate(out)
    return round(x.mean() * 100, 1)


print("\n== start/sit pairs right %", {c: pairs(full, c) for c in S})
for p in ["QB", "RB", "WR", "TE"]:
    print("  ", p, {c: pairs(full[full.pos == p], c) for c in S})

# when does the model lose to the expert average?
full["win"] = np.sign(full.e_EXP - full.e_model)  # +1 model closer
full["adv"] = full.e_model - full.e_EXP          # +: experts better by this much
def split(name, cut):
    g = full.assign(b=cut)
    o = g.groupby("b").agg(n=("adv", "size"), model=("e_model", "mean"), experts=("e_EXP", "mean"), blend=("e_blend", "mean"),
                           model_closer=("win", lambda s: (s > 0).mean()), bias_model=("model", "mean"))
    o["bias_model"] = g.groupby("b").apply(lambda h: (h.model - h.act).mean())
    o["bias_exp"] = g.groupby("b").apply(lambda h: (h.EXP - h.act).mean())
    print(f"\n== {name}\n", o.round(2))


split("gap model - expert avg", pd.cut(full.gap, [-99, -3, -1.5, -0.5, 0.5, 1.5, 3, 99]))
split("experts disagree (sd of FP/FBG/RotoBaller)", pd.cut(full.exp_sd, [-1, 0.75, 1.5, 2.5, 99]))
split("games played before this week", pd.cut(full.g, [-1, 3, 6, 8, 20]))
split("recent role: last3 - season avg", pd.cut(full.role, [-99, -4, -1.5, 1.5, 4, 99]))
split("team implied total", pd.cut(full.imp, [0, 19, 22, 25, 40]))
split("injury tag", full.status.fillna("").replace("", "none"))
split("projection size (model)", pd.cut(full.model, [0, 8, 12, 16, 40]))
split("home", full.home)
split("model has new info: teammate-out adj (mate != 0)", full.mate.fillna(0) != 0)
split("gap x position", full.pos + np.where(full.gap >= 1.5, " model high", np.where(full.gap <= -1.5, " model low", " close")))

print("\n== 15 players where the experts beat the model by the most")
cols = ["week", "pos", "player", "team", "g", "sofar", "last3", "model", "FP", "FBG", "RB", "YH", "act", "adv"]
print(full.sort_values("adv", ascending=False)[cols].head(15).round(1).to_string(index=False))
print("\n== 15 where the model beat the experts by the most")
print(full.sort_values("adv")[cols].head(15).round(1).to_string(index=False))

"""Rank scorecard for one week (Burbs): every source ordered within position, graded on actual Burbs points.
PYTHONPATH=src python3 scripts/rank_scorecard.py <week> [out_csv]
Same player set as expert_scorecard.py (frozen weekly snapshot, played, model >= 5).
Sources: Model only, Model + blend, FantasyPros ECR (position page rank), Footballguys pts, Yahoo pts, RotoBaller position-page rank.
Metrics on a set every compared source covers: pair% = share of same-position pairs put in the right order
(pairs with equal actual points skipped), rho = Spearman rank correlation with actual points."""
import re, sys, glob, itertools
import numpy as np, pandas as pd, polars as pl
from ffmodel.config import DATA
from ffmodel import weather

WK = int(sys.argv[1]); EX = "/mnt/project-files/ff-model/inputs/expert/"
norm = lambda s: re.sub(r"[^a-z]", "", re.sub(r"\b(jr|sr|ii|iii|iv|v)\b\.?", "", str(s).lower()))
act = pl.read_parquet(DATA / "processed" / "player_weeks.parquet").filter(pl.col("season") == 2026, pl.col("week") == WK).to_pandas()
t = pd.read_csv(DATA / "tracking" / f"weekly_2026_wk{WK}_burbs.csv")
t = t[t.pos.isin(["QB", "RB", "WR", "TE"]) & (t.play > 0)].copy()
t["blend"] = t.proj / (t.play / 100); t["model"] = t.blend - t.expert_adj.fillna(0)
t = t.merge(act[["player_id", "fpts_burbs"]].rename(columns={"fpts_burbs": "act"}), on="player_id")
t = t[t.model >= 5]; t["k"] = t.player.map(norm)
# higher = better for every source column
fp = pd.read_csv(glob.glob(f"{EX}fantasypros_ecr_ppr_2026wk{WK}*.csv")[0])
fp = fp[fp.fp_page.str.contains(r"/(?:qb|ppr-rb|ppr-wr|ppr-te)\.php")]
t["FantasyPros"] = -t.k.map(fp.assign(k=fp.player.map(norm)).drop_duplicates("k").set_index("k").ecr)
f = pd.concat(pd.read_csv(x) for x in glob.glob(f"{EX}fbg_weekly_2026wk{WK}_*_burbs.csv") if re.search(r"_(qb|rb|wr|te)_", x))
t["Footballguys"] = t.k.map(f.assign(k=f.Player.map(norm)).drop_duplicates("k").set_index("k").Points)
y = pd.read_csv(f"{EX}yahoo_weekly_2026wk{WK}_burbs.csv"); y = y[y.yahoo_pts > 0]
t["Yahoo"] = t.k.map(y.assign(k=y.player.map(norm)).drop_duplicates("k").set_index("k").yahoo_pts)
rb = {}
for p in ["qb", "rb", "wr", "te"]:
    for x in glob.glob(f"{EX}rotoballer_weekly_{p}_rank_2026wk{WK}.csv"):
        r = pd.read_csv(x); rb.update(dict(zip(r.Player.map(norm), -r.Rank)))
t["RotoBaller"] = t.k.map(rb)
# weather-adjusted versions (live since Dec 6): share of projection from the saved game-day forecast snapshot
WXT = weather.by_team(weather.load_snapshot(2026, WK) or [])
t["wx_share"] = [weather.share(p, WXT.get(tm)) or 0.0 for p, tm in zip(t.pos, t.team)]
t["model_wx"] = t.model * (1 + t.wx_share); t["blend_wx"] = t.blend * (1 + t.wx_share)
NAMES = {"model": "Model only", "blend": "Model + blend", "model_wx": "Model + weather", "blend_wx": "Blend + weather"}

def pairs(g, col):
    ok = n = 0
    for a, b in itertools.combinations(g.index, 2):
        if g.at[a, "act"] == g.at[b, "act"] or g.at[a, col] == g.at[b, col]:
            continue
        n += 1; ok += (g.at[a, col] > g.at[b, col]) == (g.at[a, "act"] > g.at[b, "act"])
    return ok / n if n else np.nan

rows = []
sets = {"4 sources (no Yahoo)": ["model", "blend", "model_wx", "blend_wx", "FantasyPros", "Footballguys", "RotoBaller"],
        "all 5 (Yahoo subset)": ["model", "blend", "model_wx", "blend_wx", "FantasyPros", "Footballguys", "RotoBaller", "Yahoo"]}
for setname, cols in sets.items():
    c = t.dropna(subset=cols)
    for pos in ["QB", "RB", "WR", "TE", "ALL"]:
        g = c if pos == "ALL" else c[c.pos == pos]
        for col in cols:
            if pos == "ALL":
                pr = np.average([pairs(gg, col) for _, gg in g.groupby("pos")], weights=[len(gg) * (len(gg) - 1) / 2 for _, gg in g.groupby("pos")])
                rho = np.average([gg[col].corr(gg.act, method="spearman") for _, gg in g.groupby("pos")], weights=[len(gg) for _, gg in g.groupby("pos")])
            else:
                pr = pairs(g, col); rho = g[col].corr(g.act, method="spearman")
            rows.append(dict(week=WK, league="burbs", set=setname, pos=pos, n=len(g),
                             source=NAMES.get(col, col), pair_pct=round(100 * pr, 1), rho=round(rho, 3)))
# points: average miss on the players every points source covers (RotoBaller/FantasyPros ECR are ranks; FP on model scale = consensus)
pts = ["model", "blend", "model_wx", "blend_wx", "consensus", "Footballguys", "Yahoo"]
for setname, cols in {"points, no Yahoo": pts[:-1], "points, Yahoo subset": pts}.items():
    c = t.dropna(subset=cols)
    for pos in ["QB", "RB", "WR", "TE", "ALL"]:
        g = c if pos == "ALL" else c[c.pos == pos]
        for col in cols:
            rows.append(dict(week=WK, league="burbs", set=setname, pos=pos, n=len(g), source={**NAMES, "consensus": "FantasyPros (model scale)"}.get(col, col),
                             mae=round((g.act - g[col]).abs().mean(), 2)))
out = pd.DataFrame(rows)
print(out.pivot_table(index=["set", "pos", "n"], columns="source", values="pair_pct", sort=False).to_string())
print(out.pivot_table(index=["set", "pos", "n"], columns="source", values="rho", sort=False).round(2).to_string())
print(out.pivot_table(index=["set", "pos", "n"], columns="source", values="mae", sort=False).to_string())
if len(sys.argv) > 2:
    out.to_csv(sys.argv[2], index=False); t.to_csv(sys.argv[2].replace(".csv", "_players.csv"), index=False)

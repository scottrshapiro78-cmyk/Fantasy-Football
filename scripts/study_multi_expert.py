"""Multi-expert blend backtest (Dec 7 2026): fold Footballguys, Yahoo and RotoBaller in with FantasyPros and the model.
PYTHONPATH=src python3 scripts/study_multi_expert.py [weeks...]   (default 11 12 13; Burbs scoring)

Set (same as expert_scorecard.py): frozen weekly tracking snapshot, QB/RB/WR/TE, played, model-only >= 5.
Every expert is put on the model's own point scale: within a position, the pool of snapshot players the source covers
is sorted by the source and given the model's sorted numbers for that same pool (their order, the model's numbers).
FantasyPros = the snapshot's Consensus column (already on that scale).
Variants are graded holding each week out: every weight is fitted on the other weeks only.
"""
from __future__ import annotations

import glob
import itertools
import re
import sys

import numpy as np
import pandas as pd
import polars as pl

from ffmodel.config import DATA

EX = "/mnt/project-files/ff-model/inputs/expert/"
WEEKS = [int(x) for x in sys.argv[1:]] or [11, 12, 13]
POS = ["QB", "RB", "WR", "TE"]
SRC = ["FP", "FBG", "Yahoo", "RB_"]  # RB_ = RotoBaller
norm = lambda s: re.sub(r"[^a-z]", "", re.sub(r"\b(jr|sr|ii|iii|iv|v)\b\.?", "", str(s).lower()))


def raw_sources(wk: int) -> dict[str, pd.Series]:
    """name-key -> value where higher = better (points, or minus rank)."""
    out = {}
    f = [pd.read_csv(x) for x in glob.glob(f"{EX}fbg_weekly_2026wk{wk}_*_burbs.csv") if re.search(r"_(qb|rb|wr|te)_", x)]
    if f:
        f = pd.concat(f); out["FBG"] = f.assign(k=f.Player.map(norm)).drop_duplicates("k").set_index("k").Points.astype(float)
    y = glob.glob(f"{EX}yahoo_weekly_2026wk{wk}_burbs.csv")
    if y:
        y = pd.read_csv(y[0]); y = y[y.yahoo_pts > 0]
        out["Yahoo"] = y.assign(k=y.player.map(norm)).drop_duplicates("k").set_index("k").yahoo_pts.astype(float)
    rb = {}
    for p in ["qb", "rb", "wr", "te"]:  # position pages first (the overall list can carry next week's opponents)
        for x in glob.glob(f"{EX}rotoballer_weekly_{p}_rank_2026wk{wk}.csv"):
            r = pd.read_csv(x); rb.update(dict(zip(r.Player.map(norm), -r.Rank.astype(float))))
    if not rb:
        for x in glob.glob(f"{EX}rotoballer_weekly_ppr_2026wk{wk}.csv"):
            r = pd.read_csv(x)
            col = "PTS" if "PTS" in r.columns else None
            rk = "RK" if "RK" in r.columns else "Rank"
            # points where given, overall rank as the tie-break (rank order inside a position = position order)
            v = (r[col].fillna(0).astype(float) * 1000 if col else 0) - r[rk].astype(float)
            rb.update(dict(zip(r.Player.map(norm), v)))
    if rb:
        out["RB_"] = pd.Series(rb)
    return out


def on_model_scale(t: pd.DataFrame, val: pd.Series) -> pd.Series:
    """Source order, model's numbers, within position over the players the source covers."""
    res = pd.Series(np.nan, index=t.index)
    for _, g in t.assign(v=val).dropna(subset=["v"]).groupby("pos"):
        order = g.sort_values("v", ascending=False).index
        res.loc[order] = np.sort(g.model.values)[::-1]
    return res


def load(wk: int) -> pd.DataFrame:
    act = pl.read_parquet(DATA / "processed" / "player_weeks.parquet").filter(pl.col("season") == 2026, pl.col("week") == wk).to_pandas()
    t = pd.read_csv(DATA / "tracking" / f"weekly_2026_wk{wk}_burbs.csv")
    t = t[t.pos.isin(POS) & (t.play > 0)].copy()
    t["live"] = t.proj / (t.play / 100)
    t["model"] = t.live - t.expert_adj.fillna(0)
    t["k"] = t.player.map(norm)
    # scale conversion uses the whole snapshot pool (before the played / 5+ filter, which needs hindsight)
    t["FP"] = t.consensus
    for name, s in raw_sources(wk).items():
        t[name + "_raw"] = t.k.map(s)
        t[name] = on_model_scale(t, t[name + "_raw"])
    for s in SRC:
        if s not in t:
            t[s] = np.nan
    t = t.merge(act[["player_id", "fpts_burbs"]].rename(columns={"fpts_burbs": "act"}), on="player_id")
    t = t[t.model >= 5].copy()
    t["week"] = wk
    return t


def expert_avg(d: pd.DataFrame, w: dict[str, dict[str, float]]) -> pd.Series:
    """Weighted average of the available experts (weights renormalised over what each player has)."""
    num = pd.Series(0.0, index=d.index); den = pd.Series(0.0, index=d.index)
    for s in SRC:
        ws = d.pos.map({p: w[p].get(s, 0) for p in POS}).astype(float)
        has = d[s].notna()
        num += np.where(has, ws * d[s].fillna(0), 0); den += np.where(has, ws, 0)
    return (num / den.replace(0, np.nan))


def combine(d: pd.DataFrame, E: pd.Series, a_up: dict, a_dn: dict, cap: float | None = None) -> pd.Series:
    up = d.model > E
    a = np.where(up, d.pos.map(a_up), d.pos.map(a_dn)).astype(float)
    out = (1 - a) * d.model + a * E
    if cap is not None:
        out = np.where(E.notna() & (out > E + cap), E + cap, out)
    return pd.Series(np.where(E.isna(), d.model, out), index=d.index)


def acc_weights(tr: pd.DataFrame, shrink: float, power: float = 2.0) -> dict:
    """Per position: weight each expert by 1/MAE^power on the training weeks, shrunk toward equal weights."""
    w = {}
    for p in POS:
        g = tr[tr.pos == p]
        m = {s: (g.act - g[s]).abs().mean() for s in SRC if g[s].notna().sum() >= 8}
        if not m:
            w[p] = {s: 1.0 for s in SRC}; continue
        inv = {s: v ** -power for s, v in m.items()}
        tot = sum(inv.values()); eq = 1 / len(inv)
        w[p] = {s: (1 - shrink) * inv[s] / tot + shrink * eq for s in inv}
    return w


GRID_A = [0.0, 0.25, 0.5, 0.75, 1.0]
GRID_SHRINK = [0.0, 0.5, 1.0]
GRID_CAP = [None, 3.0, 2.0, 1.0, 0.0]


def fit(tr: pd.DataFrame, per_pos: bool):
    """Pick shrink, cap and model weights (up/down) to minimise the training miss."""
    best = None
    for sh in GRID_SHRINK:
        w = acc_weights(tr, sh); E = expert_avg(tr, w)
        for cap in GRID_CAP:
            if per_pos:
                a_up, a_dn = {}, {}
                for p in POS:
                    m = tr.pos == p
                    sc = {(u, dn): (tr.act[m] - combine(tr[m], E[m], {p: u}, {p: dn}, cap)).abs().mean()
                          for u, dn in itertools.product(GRID_A, GRID_A)}
                    a_up[p], a_dn[p] = min(sc, key=sc.get)
            else:
                sc = {(u, dn): (tr.act - combine(tr, E, dict.fromkeys(POS, u), dict.fromkeys(POS, dn), cap)).abs().mean()
                      for u, dn in itertools.product(GRID_A, GRID_A)}
                u, dn = min(sc, key=sc.get); a_up, a_dn = dict.fromkeys(POS, u), dict.fromkeys(POS, dn)
            err = (tr.act - combine(tr, E, a_up, a_dn, cap)).abs().mean()
            if best is None or err < best[0]:
                best = (err, sh, w, cap, a_up, a_dn)
    return best[1:]


def main():
    d = pd.concat([load(w) for w in WEEKS], ignore_index=True)
    print("players per week:", d.groupby("week").size().to_dict())
    print("coverage (share with a value):"); print(d.groupby("week")[SRC].apply(lambda g: g.notna().mean().round(2)).to_string())
    preds = []
    for hold in WEEKS:
        tr, te = d[d.week != hold], d[d.week == hold].copy()
        eq = expert_avg(te, {p: dict.fromkeys(SRC, 1.0) for p in POS})
        te["Experts equal avg"] = eq
        # fixed rule with no fitting: experts equal-weighted, model gets 1/(n+1) share like one more expert, capped 1 pt above experts
        te["Equal 5-way, cap"] = combine(te, eq, dict.fromkeys(POS, 0.8), dict.fromkeys(POS, 0.8), 1.0)
        for per_pos in (False, True):
            sh, w, cap, a_up, a_dn = fit(tr, per_pos)
            E = expert_avg(te, w)
            name = "Fitted blend (per position)" if per_pos else "Fitted blend (one setting)"
            te[name] = combine(te, E, a_up, a_dn, cap)
            print(f"hold wk{hold} {name}: shrink {sh}, cap {cap}, model weight up {({p: 1 - a_up[p] for p in POS})}, "
                  f"down {({p: 1 - a_dn[p] for p in POS})}")
            print("   expert weights:", {p: {s: round(v, 2) for s, v in w[p].items()} for p in POS})
        preds.append(te)
    r = pd.concat(preds)
    for s in SRC:  # raw-points versions of the points sources, for reference
        pass
    cols = ["model", "live", "FP", "FBG", "Yahoo", "RB_", "FBG_raw", "Yahoo_raw", "Experts equal avg", "Equal 5-way, cap",
            "Fitted blend (one setting)", "Fitted blend (per position)"]
    names = {"model": "Model only", "live": "Live blend (model+FP)", "FP": "FantasyPros", "FBG": "Footballguys", "Yahoo": "Yahoo",
             "RB_": "RotoBaller", "FBG_raw": "Footballguys (own pts)", "Yahoo_raw": "Yahoo (own pts)"}
    for label, sub in [("All players (missing source = skipped)", r), ("Players every source covers", r.dropna(subset=["FP", "FBG", "Yahoo", "RB_"]))]:
        print(f"\n== {label}")
        rows = []
        for pos in POS + ["ALL"]:
            g = sub if pos == "ALL" else sub[sub.pos == pos]
            for c in cols:
                h = g.dropna(subset=[c])
                rows.append(dict(pos=pos, src=names.get(c, c), n=len(h), mae=(h.act - h[c]).abs().mean(),
                                 **{f"wk{w}": (h[h.week == w].act - h[h.week == w][c]).abs().mean() for w in WEEKS}))
        t = pd.DataFrame(rows)
        print(t.pivot(index="src", columns="pos", values="mae").reindex([names.get(c, c) for c in cols])[POS + ["ALL"]].round(2).to_string())
        print(t[t.pos == "ALL"].set_index("src")[["n"] + [f"wk{w}" for w in WEEKS]].round(2).to_string())
    r.to_csv("/tmp/multi_expert_preds.csv", index=False)


if __name__ == "__main__":
    main()

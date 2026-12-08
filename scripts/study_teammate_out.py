"""Dec 6 2026: when a team's lead RB, top pass catchers or starting offensive linemen sit, how do the QB and the other
skill players score, beyond what the weekly model already uses? Asked by Scott for Jacksonville week 13 (Tuten,
Parker Washington, Strange out; a tackle out).
Run: FF_DATA=data_2006 FF_FIRST_SEASON=2006 PYTHONPATH=src python3 scripts/study_teammate_out.py

Pre-registered (rule 14, written before looking at results):
  Window: regular season weeks 5-17. Skill-player absences 2006-2025; offensive line 2013-2025 (nflverse snap counts
  start 2013 in this cache); left tackle 2013-2025 (nflverse depth charts: depth_position LT, depth team 1 through
  2024; pos_abb LT, pos_rank 1 from 2025).
  Player-weeks: QB/RB/WR/TE with 3+ games and 6+ PPG so far (same pool as the weather study).
  Model proxy (as in study_weather.py): PPG so far + MATCH x opponent effect + VEGAS x (implied - team's own average),
  QBs on the calibrated QB_CAL formula. The betting line already moves for big absences, so these effects are
  measured BEYOND the line, which is what the model would add.
  Leaders, decided from the team's earlier games this season (each must have played 2+ of the team's last 3 games, so
  only fresh absences count: a long absence is already in everyone's recent numbers):
    RB1  = most (carries + targets) per game among RBs, 10+ a game
    WR1 / WR2 = most / second-most targets per game among WRs, 5+ / 4+ a game
    TE1  = most targets per game among TEs, 3+ a game
    OL starters = the 5 linemen with the most offensive snaps so far; ol_out = how many of them took 0 snaps
    LT  = the player most often listed as first-team left tackle in the team's earlier weeks
  "Out" = no box-score row (skill) / no offensive snaps (line) in this game.
  Flags tested per target position (only combinations the weekly model does not already cover: a backup at the same
  position already gets his own fill-in bump, other WRs already get a bump when the WR1 sits, the TE1 +0.9):
    QB: rb1, wr1, wr2, te1, ol1 (exactly one OL starter out), ol2 (2+), lt
    RB: wr1, wr2, te1, ol1, ol2, lt            (rows where the RB1 himself sits are dropped: fill-in covers them)
    WR: rb1, wr2, te1, ol1, ol2, lt            (rows where the WR1 sits are dropped)
    TE: rb1, wr1, wr2, ol1, ol2, lt            (rows where the TE1 sits are dropped)
  Effects are multiplicative (share of the projection), least squares on the residual with a constant (as in the
  weather study). Production variant keeps a term only if |t| >= 2 inside each training fold.
  Metric: leave-one-season-out mean absolute miss, all player-weeks (rule 5: adopt only if >= 2% better) and the
  affected player-weeks only (any flag on). Final check: fit 2006-2024, test 2025.
"""
import re

import numpy as np
import pandas as pd
import polars as pl

from ffmodel import data
from ffmodel.config import DATA

FIRST, LAST, OL_FIRST = 2006, 2025, 2013
POS = ["QB", "RB", "WR", "TE"]
MATCH = {"QB": 0.09, "RB": 0.45, "WR": 0.35, "TE": 0.55}
VEGAS = {"QB": 0.445, "RB": 0.075, "WR": 0.0, "TE": 0.075}
QB_CAL = {"c": 5.287, "base": 0.662, "lvl": 0.21}
FLAGS = {"QB": ["rb1", "wr1", "wr2", "te1", "ol1", "ol2", "lt"],
         "RB": ["wr1", "wr2", "te1", "ol1", "ol2", "lt"],
         "WR": ["rb1", "wr2", "te1", "ol1", "ol2", "lt"],
         "TE": ["rb1", "wr1", "wr2", "ol1", "ol2", "lt"]}
DROP = {"RB": "rb1", "WR": "wr1", "TE": "te1"}  # the next man up at his own position is covered by fillin
LEAD = {"rb1": ("RB", 0, 10.0), "wr1": ("WR", 0, 5.0), "wr2": ("WR", 1, 4.0), "te1": ("TE", 0, 3.0)}
TMIN = 2.0
# [Added AFTER seeing the pre-registered results above, so post hoc and labelled as such in the log:] keep a term only if
# |t| >= 2 AND its sign matches the prior (a missing pass catcher / RB raises the other pass catchers and lowers or does
# not change the QB; a missing lineman lowers everyone). Tests whether the wrong-sign terms were just noise.
SIGN = {"rb1": {"QB": -1, "RB": 0, "WR": 1, "TE": 1}, "wr1": {"QB": -1, "RB": 1, "WR": 1, "TE": 1},
        "wr2": {"QB": -1, "RB": 1, "WR": 1, "TE": 1}, "te1": {"QB": -1, "RB": 1, "WR": 1, "TE": 1},
        "ol1": -1, "ol2": -1, "lt": -1}
OLPOS = ["T", "G", "C", "OL", "OT", "OG"]


def _norm(s: str) -> str:
    s = re.sub(r"\b(jr|sr|ii|iii|iv|v)\b\.?", "", str(s).lower())
    return re.sub(r"[^a-z]", "", s)


def team_games() -> pd.DataFrame:
    sc = data.schedules(list(range(FIRST, LAST + 1))).filter(pl.col("game_type") == "REG").to_pandas()
    tg = pd.concat([sc[["game_id", "season", "week", "home_team"]].rename(columns={"home_team": "team"}),
                    sc[["game_id", "season", "week", "away_team"]].rename(columns={"away_team": "team"})])
    return tg.sort_values(["team", "season", "week"]).reset_index(drop=True)


def skill_absences(tg: pd.DataFrame) -> pd.DataFrame:
    """Per team-game: was the RB1 / WR1 / WR2 / TE1 (decided from earlier games) out?"""
    w = (pl.read_parquet(DATA / "processed" / "player_weeks.parquet")
         .filter(pl.col("season").is_between(FIRST, LAST), pl.col("position").is_in(["RB", "WR", "TE"]))
         .select("player_id", "position", "season", "week", "team",
                 (pl.col("carries").fill_null(0) + pl.col("targets").fill_null(0)).alias("opp"),
                 pl.col("targets").fill_null(0).alias("tg")).to_pandas())
    rows = []
    for (team, season), g in tg.groupby(["team", "season"]):
        ws = g.week.tolist()
        pw = w[(w.team == team) & (w.season == season)]
        for i, wk in enumerate(ws):
            r = {"team": team, "season": season, "week": wk}
            if i < 3:
                rows.append(r)
                continue
            prev, last3 = ws[:i], set(ws[max(0, i - 3):i])
            hist = pw[pw.week.isin(prev)]
            now = set(pw[pw.week == wk].player_id)
            fresh = hist[hist.week.isin(last3)].groupby("player_id").size()
            fresh = set(fresh[fresh >= 2].index)
            for f, (pos, k, mn) in LEAD.items():
                h = hist[(hist.position == pos) & hist.player_id.isin(fresh)]
                col = "opp" if pos == "RB" else "tg"
                pg = h.groupby("player_id")[col].mean().sort_values(ascending=False)
                if len(pg) > k and pg.iloc[k] >= mn:
                    r[f] = pg.index[k] not in now
                    r[f + "_id"] = pg.index[k]
            rows.append(r)
    return pd.DataFrame(rows)


def lt_names() -> pd.DataFrame:
    """First-team left tackle per team-season-week (name), 2013+."""
    out = []
    for s in range(OL_FIRST, LAST + 1):
        d = data.depth_charts([s])[0].to_pandas()
        if "depth_position" in d.columns:
            d = d[(d.depth_position.str.strip() == "LT") & (d.depth_team.astype(str) == "1") & (d.game_type == "REG")]
            out.append(pd.DataFrame({"season": s, "team": d.club_code, "week": d.week.astype(int), "lt": d.full_name.map(_norm)}))
        else:  # 2025+ snapshots: map each snapshot date to the next game week
            d = d[(d.pos_abb == "LT") & (d.pos_rank == 1)].copy()
            d["date"] = pd.to_datetime(d.dt).dt.tz_localize(None).dt.normalize()
            sc = data.schedules([s]).filter(pl.col("game_type") == "REG").to_pandas()
            wk = sc.groupby("week").gameday.min().reset_index()
            wk["start"] = pd.to_datetime(wk.gameday) - pd.Timedelta(days=4)
            d = d.sort_values("date")
            d["week"] = d.date.map(lambda x: wk[wk.start <= x].week.max())
            d = d.dropna(subset=["week"])
            out.append(pd.DataFrame({"season": s, "team": d.team, "week": d.week.astype(int), "lt": d.player_name.map(_norm)}))
    lt = pd.concat(out).drop_duplicates()
    lt["team"] = lt.team.replace({"JAC": "JAX", "LAR": "LA", "STL": "LA", "SD": "LAC", "OAK": "LV"})
    return lt


def ol_absences(tg: pd.DataFrame) -> pd.DataFrame:
    sn = (data.snap_counts(list(range(OL_FIRST, LAST + 1)))
          .filter(pl.col("game_type") == "REG", pl.col("position").is_in(OLPOS))
          .select("season", "week", "team", "player", pl.col("offense_snaps").cast(pl.Float64)).to_pandas())
    sn["nm"] = sn.player.map(_norm)
    sn["team"] = sn.team.replace({"JAC": "JAX", "LAR": "LA", "STL": "LA", "SD": "LAC", "OAK": "LV"})
    lt = lt_names()
    rows = []
    for (team, season), g in tg[tg.season >= OL_FIRST].groupby(["team", "season"]):
        ws = g.week.tolist()
        ps = sn[(sn.team == team) & (sn.season == season)]
        lts = lt[(lt.team == team) & (lt.season == season)]
        for i, wk in enumerate(ws):
            r = {"team": team, "season": season, "week": wk}
            if i < 3 or ps.empty:
                rows.append(r)
                continue
            prev, last3 = ws[:i], ws[max(0, i - 3):i]
            hist = ps[ps.week.isin(prev)]
            played3 = hist[hist.week.isin(last3) & (hist.offense_snaps > 0)].groupby("nm").size()
            fresh = set(played3[played3 >= 2].index)
            top = hist[hist.nm.isin(fresh)].groupby("nm").offense_snaps.sum().sort_values(ascending=False).head(5)
            now = set(ps[(ps.week == wk) & (ps.offense_snaps > 0)].nm)
            if now:
                r["ol_out"] = sum(n not in now for n in top.index)
                lp = lts[lts.week.isin(prev)]["lt"].value_counts()
                lp = [n for n in lp.index if n in fresh]
                if lp:
                    r["lt"] = lp[0] not in now
            rows.append(r)
    return pd.DataFrame(rows)


def frame() -> pl.DataFrame:
    pw = (pl.read_parquet(DATA / "processed" / "player_weeks.parquet")
          .filter(pl.col("position").is_in(POS), pl.col("week") <= 17, pl.col("season").is_between(FIRST, LAST))
          .select("player_id", "position", "season", pl.col("week").cast(pl.Int32), "team", "opponent_team",
                  "game_id", pl.col("fpts_burbs").alias("pts"))
          .drop_nulls("pts").sort("player_id", "season", "week"))
    pw = pw.with_columns((pl.col("pts").cum_sum().over("player_id", "season") - pl.col("pts")).alias("cum"),
                         (pl.col("pts").cum_count().over("player_id", "season") - 1).alias("g_before"))
    pw = pw.with_columns((pl.col("cum") / pl.col("g_before")).alias("sofar"))
    res = pw.filter(pl.col("g_before") >= 2).with_columns((pl.col("pts") - pl.col("sofar")).alias("r"))
    dw = res.group_by("season", "opponent_team", "position", "week").agg(pl.col("r").sum().alias("rs")).sort("week")
    dw = dw.with_columns((pl.col("rs").cum_sum().over("season", "opponent_team", "position") - pl.col("rs")).alias("rs_b"),
                         (pl.col("week").cum_count().over("season", "opponent_team", "position") - 1).alias("gm_b"))
    dw = dw.with_columns((pl.col("rs_b") / (pl.col("gm_b") + 4)).alias("eff")).select(
        "season", "opponent_team", "position", "week", "eff")
    sc = data.schedules(list(range(FIRST, LAST + 1))).filter(pl.col("game_type") == "REG")
    imp = pl.concat([sc.select("season", pl.col("week").cast(pl.Int32), pl.col("home_team").alias("team"),
                               ((pl.col("total_line") + pl.col("spread_line")) / 2).alias("imp")),
                     sc.select("season", pl.col("week").cast(pl.Int32), pl.col("away_team").alias("team"),
                               ((pl.col("total_line") - pl.col("spread_line")) / 2).alias("imp"))]).sort("week")
    imp = imp.with_columns(((pl.col("imp").cum_sum().over("season", "team") - pl.col("imp")) /
                            (pl.col("week").cum_count().over("season", "team") - 1)).alias("avg_imp"))
    lg = imp.group_by("season").agg(pl.col("imp").mean().alias("lg_imp"))
    d = (pw.filter(pl.col("week").is_between(5, 17), pl.col("g_before") >= 3, pl.col("sofar") >= 6)
         .join(dw, on=["season", "opponent_team", "position", "week"], how="left")
         .join(imp, on=["season", "week", "team"], how="left").join(lg, on="season", how="left")
         .with_columns(pl.col("eff").fill_null(0), (pl.col("imp") - pl.col("avg_imp")).fill_null(0).alias("dimp"),
                       (pl.col("imp") - pl.col("lg_imp")).fill_null(0).alias("dlvl")))
    proxy = (pl.when(pl.col("position") == "QB")
             .then(QB_CAL["c"] + QB_CAL["base"] * pl.col("sofar") + QB_CAL["lvl"] * pl.col("dlvl"))
             .otherwise(pl.col("sofar")))
    for p in POS:
        proxy = proxy + pl.when(pl.col("position") == p).then(MATCH[p] * pl.col("eff") + VEGAS[p] * pl.col("dimp")).otherwise(0)
    d = d.with_columns(proxy.clip(0).alias("proj"))

    tg = team_games()
    sk = skill_absences(tg)
    ol = ol_absences(tg)
    ab = sk.merge(ol, on=["team", "season", "week"], how="left")
    for f in ["rb1", "wr1", "wr2", "te1", "lt"]:
        ab[f] = ab[f].astype("boolean").fillna(False).astype(bool)
    ab["ol_out"] = ab.ol_out.fillna(0)
    ab["ol1"] = ab.ol_out == 1
    ab["ol2"] = ab.ol_out >= 2
    keep = ["team", "season", "week", "rb1", "wr1", "wr2", "te1", "ol1", "ol2", "lt", "rb1_id", "wr1_id", "wr2_id", "te1_id"]
    ab = pl.from_pandas(ab[keep]).with_columns(pl.col("season").cast(pl.Int32), pl.col("week").cast(pl.Int32))
    d = d.with_columns(pl.col("season").cast(pl.Int32)).join(ab, on=["team", "season", "week"], how="left")
    # a player is never "missing himself"; his own flag is off
    for f in ["rb1", "wr1", "wr2", "te1"]:
        d = d.with_columns((pl.col(f).fill_null(False) & (pl.col(f + "_id").fill_null("") != pl.col("player_id"))).alias(f))
    return d.with_columns([pl.col(c).fill_null(False) for c in ["ol1", "ol2", "lt"]])


def _X(q, cols):
    return np.column_stack([q["proj"].to_numpy() * (q[c].cast(pl.Float64).to_numpy() if c != "one" else 1.0) for c in cols])


def fit(q, cols):
    return np.linalg.lstsq(_X(q, cols), (q["pts"] - q["proj"]).to_numpy(), rcond=None)[0]


def fit_t(q, cols):
    X, y = _X(q, cols), (q["pts"] - q["proj"]).to_numpy()
    keep = list(range(len(cols)))
    while True:
        Xk = X[:, keep]
        b = np.linalg.lstsq(Xk, y, rcond=None)[0]
        r = y - Xk @ b
        se = np.sqrt(np.diag(np.linalg.pinv(Xk.T @ Xk)) * r.var())
        weak = [k for i, k in enumerate(keep) if k != 0 and abs(b[i] / se[i]) < TMIN]
        if not weak:
            out = np.zeros(len(cols))
            out[keep] = b
            return out
        keep.remove(min(weak, key=lambda k: abs(b[keep.index(k)] / se[keep.index(k)])))


def fit_sign(q, cols):
    p = q["position"][0]
    allowed = ["one"] + [c for c in cols[1:] if (SIGN[c] if isinstance(SIGN[c], int) else SIGN[c][p]) != 0]
    while True:
        b = fit_t(q, allowed)
        bad = [c for c, v in zip(allowed[1:], b[1:]) if v != 0 and
               np.sign(v) != (SIGN[c] if isinstance(SIGN[c], int) else SIGN[c][p])]
        if not bad:
            out = np.zeros(len(cols))
            for c, v in zip(allowed, b):
                out[cols.index(c)] = v
            return out
        allowed.remove(bad[0])


def apply(q, cols, b):
    return q["proj"].to_numpy() + _X(q, cols) @ b


def subset(d, p):
    q = d.filter(pl.col("position") == p)
    if p in DROP:
        q = q.filter(~pl.col(DROP[p]))
    return q


def main():
    d = frame()
    print(f"player-weeks {d.height:,} ({FIRST}-{LAST}, weeks 5-17, 3+ games, 6+ PPG so far)")
    print("\nHow often each absence happens (player-weeks of the target position with the flag on)")
    for p in POS:
        q = subset(d, p)
        print(f"  {p} n={q.height:,}: " + ", ".join(f"{f} {int(q[f].sum()):,}" for f in FLAGS[p]))
    print("\nRaw: actual / proxy (ratio of sums; 1.00 = scored as projected). OL / LT rows only 2013+.")
    for p in POS:
        q = subset(d, p)
        base = q.filter(~pl.any_horizontal([pl.col(f) for f in FLAGS[p]]))
        parts = [f"none {base['pts'].sum() / base['proj'].sum():.3f}"]
        for f in FLAGS[p]:
            z = q.filter(pl.col(f))
            parts.append(f"{f} {z['pts'].sum() / max(z['proj'].sum(), 1):.3f}")
        print(f"  {p}: " + ", ".join(parts))

    print("\nFull-sample fit (share of projection, +/- standard error)")
    for p in POS:
        q, cols = subset(d, p), ["one"] + FLAGS[p]
        X, y = _X(q, cols), (q["pts"] - q["proj"]).to_numpy()
        b = np.linalg.lstsq(X, y, rcond=None)[0]
        se = np.sqrt(np.diag(np.linalg.pinv(X.T @ X)) * (y - X @ b).var())
        print(f"  {p}: " + ", ".join(f"{c} {100 * v:+.1f}% +/-{100 * s:.1f}" for c, v, s in zip(cols[1:], b[1:], se[1:])))

    for lo in (FIRST, 2018):
        print(f"\nLeave-one-season-out, test seasons {lo}-{LAST}; mean absolute miss; 'hit' = player-weeks with any flag on")
        for vname, fitter in (("all terms", fit), ("production (t>=2)", fit_t), ("POST HOC t>=2+sign", fit_sign)):
            for p in POS:
                q, cols = subset(d, p), ["one"] + FLAGS[p]
                e0s, e1s, ms, bs, better = [], [], [], [], 0
                for s in range(lo, LAST + 1):
                    tr, te = q.filter(pl.col("season") != s), q.filter(pl.col("season") == s)
                    if te.height == 0:
                        continue
                    b, b0 = fitter(tr, cols), fit(tr, ["one"])
                    bs.append(b[1:])
                    y = te["pts"].to_numpy()
                    e0, e1 = np.abs(apply(te, ["one"], b0) - y), np.abs(apply(te, cols, b) - y)
                    m = te.select(pl.any_horizontal([pl.col(f) for f in FLAGS[p]])).to_series().to_numpy()
                    e0s.append(e0); e1s.append(e1); ms.append(m)
                    better += e1[m].mean() < e0[m].mean() if m.any() else 0
                e0, e1, m = np.concatenate(e0s), np.concatenate(e1s), np.concatenate(ms)
                bm = np.median(np.array(bs), axis=0)
                print(f"  {vname:<18} {p}: all {e0.mean():.3f} -> {e1.mean():.3f} ({100 * (e1.mean() / e0.mean() - 1):+.2f}%), "
                      f"hit n={m.sum():,} {e0[m].mean():.3f} -> {e1[m].mean():.3f} ({100 * (e1[m].mean() / e0[m].mean() - 1):+.2f}%), "
                      f"hit games better in {better}/{len(bs)} seasons | median "
                      + ", ".join(f"{c} {100 * v:+.1f}%" for c, v in zip(FLAGS[p], bm)))

    for lbl, fitter in (("production rule", fit_t), ("POST HOC t>=2+sign", fit_sign)):
      print(f"\nFinal check: fit 2006-2024, test 2025 ({lbl})")
      for p in POS:
        q, cols = subset(d, p), ["one"] + FLAGS[p]
        tr, te = q.filter(pl.col("season") < 2025), q.filter(pl.col("season") == 2025)
        b, b0 = fitter(tr, cols), fit(tr, ["one"])
        y = te["pts"].to_numpy()
        e0, e1 = np.abs(apply(te, ["one"], b0) - y), np.abs(apply(te, cols, b) - y)
        m = te.select(pl.any_horizontal([pl.col(f) for f in FLAGS[p]])).to_series().to_numpy()
        print(f"  {p}: all {e0.mean():.3f} -> {e1.mean():.3f} ({100 * (e1.mean() / e0.mean() - 1):+.2f}%), "
              f"hit n={m.sum()} {e0[m].mean():.3f} -> {e1[m].mean():.3f} ({100 * (e1[m].mean() / e0[m].mean() - 1):+.2f}%)")

    for lbl, fitter in (("|t| >= 2", fit_t), ("POST HOC |t| >= 2 and expected sign", fit_sign)):
        print(f"\nCoefficients on all of 2006-2025, {lbl} (share of projection; 0 = dropped)")
        for p in POS:
            b = fitter(subset(d, p), ["one"] + FLAGS[p])
            print(f"  {p}: " + ", ".join(f"{c} {100 * v:+.1f}%" for c, v in zip(FLAGS[p], b[1:])))


if __name__ == "__main__":
    main()

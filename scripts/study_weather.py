"""Dec 6 2026: does game-day weather (wind, rain/snow, cold) move weekly fantasy scoring beyond what the model already
uses (the betting line, which bookmakers already lower for bad weather)? Run with FF_DATA=data_2006 FF_FIRST_SEASON=2006
after `scripts/build_history.py` and `scripts/fetch_pbp_weather.py` (game weather strings from nflverse play-by-play).

Pre-registered (rule 14, written before looking at results):
  Window: 2006-2025 regular season, weeks 5-17 (game weather exists from 2006 in nflverse schedules / play-by-play), and
  2018-2025 reported separately for rule 5. Player-weeks: QB/RB/WR/TE with 3+ games and 6+ PPG so far, kickers with 3+ games.
  Weather: dome or closed roof = indoor. Outdoor/open: wind mph (schedule `wind`, else parsed from the play-by-play
  weather string), precipitation (weather text says rain / snow / showers / drizzle / sleet / thunder, not "chance of"),
  temperature F.
  Model proxy (the model's own weekly projection, as in study_weekly_long.py): PPG so far + MATCH[pos] x opponent effect
  so far + VEGAS[pos] x (implied points - team's season average so far); QBs use the calibrated QB_CAL formula from
  build_weekly.py. Residual = actual Burbs points - proxy.
  Hypothesis: high wind (15+ mph, and more at 20+) lowers QB / WR / TE / K scoring beyond the line; precipitation and
  freezing cold lower passing a little; RBs gain slightly or are unchanged.
  Variants: (A) wind bins only (10-14, 15-19, 20+ mph vs calm/indoor); (B) A + rain + snow + temp <= 25F.
  [Added after A/B, before its results: (C) the production candidate: wind 10-14, wind 15+, precipitation (rain or
  snow), temp <= 25F, each term kept only when its own fit has |t| >= 2 (decided inside each training fold), so the
  production rule itself is what is tested.]
  Effects are multiplicative (share of the projection), fitted by least squares on the residual, per position, with a
  constant share fitted alongside (and also given to the no-weather baseline) so the weather terms measure weather
  against calm / indoor games, not the proxy's overall bias. [Dec 6 correction: the first run had no constant, so the
  proxy's ~4% overall over-projection leaked into the weather terms; numbers reported are from the corrected run.]
  Metric: leave-one-season-out mean absolute miss per position, all player-weeks (rule 5: adopt only if >= 2% better),
  and the same metric on the weather games only (the games the adjustment touches). Final check: 2025 held out.
"""
import re

import numpy as np
import polars as pl

from ffmodel import data
from ffmodel.config import DATA

FIRST, LAST = 2006, 2025
POS = ["QB", "RB", "WR", "TE", "K"]
MATCH = {"QB": 0.09, "RB": 0.45, "WR": 0.35, "TE": 0.55, "K": 0.0}
VEGAS = {"QB": 0.445, "RB": 0.075, "WR": 0.0, "TE": 0.075, "K": 0.13}
QB_CAL = {"c": 5.287, "base": 0.662, "lvl": 0.21}


def game_weather() -> pl.DataFrame:
    """One row per game: indoor flag, wind mph, rain, snow, temp F (2006+)."""
    sc = data.schedules(list(range(FIRST, LAST + 1))).filter(pl.col("game_type") == "REG")
    pbp = pl.read_parquet(DATA / "raw" / "pbp_weather.parquet").select("game_id", "weather")
    g = sc.select("game_id", "season", pl.col("week").cast(pl.Int32), "home_team", "away_team", "roof", "temp", "wind",
                  "spread_line", "total_line").join(pbp, on="game_id", how="left")
    txt = pl.col("weather").fill_null("").str.to_lowercase()
    wind_txt = txt.str.extract(r"wind:\s*(?:[a-z]+\s+)?(\d+)\s*mph", 1).cast(pl.Int32, strict=False)
    calm = txt.str.contains(r"wind:\s*calm")
    temp_txt = txt.str.extract(r"temp:\s*(-?\d+)", 1).cast(pl.Int32, strict=False)
    wet = txt.str.replace_all(r"chance of [a-z ]+", "")
    return g.with_columns(
        (~pl.col("roof").is_in(["outdoors", "open"])).alias("indoor"),
        pl.coalesce(pl.col("wind"), wind_txt, pl.when(calm).then(0)).alias("wind_mph"),
        pl.coalesce(pl.col("temp"), temp_txt).alias("temp_f"),
        wet.str.contains(r"snow|flurr|sleet|blizzard").alias("snow"),
        (wet.str.contains(r"rain|shower|drizzle|thunder|storm") & ~wet.str.contains(r"snow")).alias("rain"),
    )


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
    gw = game_weather()
    imp = pl.concat([gw.select("season", "week", pl.col("home_team").alias("team"),
                               ((pl.col("total_line") + pl.col("spread_line")) / 2).alias("imp")),
                     gw.select("season", "week", pl.col("away_team").alias("team"),
                               ((pl.col("total_line") - pl.col("spread_line")) / 2).alias("imp"))]).sort("week")
    imp = imp.with_columns(((pl.col("imp").cum_sum().over("season", "team") - pl.col("imp")) /
                            (pl.col("week").cum_count().over("season", "team") - 1)).alias("avg_imp"))
    lg = imp.group_by("season").agg(pl.col("imp").mean().alias("lg_imp"))
    d = (pw.filter(pl.col("week").is_between(5, 17), pl.col("g_before") >= 3,
                   (pl.col("sofar") >= 6) | (pl.col("position") == "K"))
         .join(dw, on=["season", "opponent_team", "position", "week"], how="left")
         .join(imp, on=["season", "week", "team"], how="left").join(lg, on="season", how="left")
         .join(gw.select("game_id", "indoor", "wind_mph", "temp_f", "rain", "snow"), on="game_id", how="left")
         .with_columns(pl.col("eff").fill_null(0), (pl.col("imp") - pl.col("avg_imp")).fill_null(0).alias("dimp"),
                       (pl.col("imp") - pl.col("lg_imp")).fill_null(0).alias("dlvl")))
    proxy = (pl.when(pl.col("position") == "QB")
             .then(QB_CAL["c"] + QB_CAL["base"] * pl.col("sofar") + QB_CAL["lvl"] * pl.col("dlvl"))
             .otherwise(pl.col("sofar")))
    for p in POS:
        proxy = proxy + pl.when(pl.col("position") == p).then(
            MATCH[p] * pl.col("eff") + VEGAS[p] * pl.col("dimp")).otherwise(0)
    out = pl.col("indoor").fill_null(True).not_()
    w = pl.col("wind_mph").fill_null(0)
    return d.with_columns(proxy.clip(0).alias("proj")).with_columns(
        (out & w.is_between(10, 14)).alias("w10"), (out & w.is_between(15, 19)).alias("w15"), (out & (w >= 20)).alias("w20"),
        (out & pl.col("rain").fill_null(False)).alias("rain_o"), (out & pl.col("snow").fill_null(False)).alias("snow_o"),
        (out & (pl.col("temp_f").fill_null(99) <= 25)).alias("cold"),
        (out & (w >= 15)).alias("w15p"), (out & (pl.col("rain").fill_null(False) | pl.col("snow").fill_null(False))).alias("wet"),
    )


VARIANTS = {"A wind": ["one", "w10", "w15", "w20"],
            "B wind+precip+cold": ["one", "w10", "w15", "w20", "rain_o", "snow_o", "cold"],
            "C production (t>=2)": ["one", "w10", "w15p", "wet", "cold"]}
TMIN = 2.0  # variant C keeps a weather term only if |t| >= 2 in the training data


def fit_t(q: pl.DataFrame, cols: list[str]) -> np.ndarray:
    """Fit, then zero any weather term (not the constant) with |t| < TMIN and refit the rest. Returns full-length betas."""
    X = _X(q, cols)
    y = (q["pts"] - q["proj"]).to_numpy()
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
        worst = min(weak, key=lambda k: abs(b[keep.index(k)] / se[keep.index(k)]))
        keep.remove(worst)


def _X(q: pl.DataFrame, cols: list[str]) -> np.ndarray:
    return np.column_stack([q["proj"].to_numpy() * (q[c].cast(pl.Float64).to_numpy() if c != "one" else 1.0)
                            for c in cols])


def fit(q: pl.DataFrame, cols: list[str]) -> np.ndarray:
    """Multiplicative effects: residual = proj x sum(beta_k x flag_k), least squares. cols include "one" (constant)."""
    X = _X(q, cols)
    y = (q["pts"] - q["proj"]).to_numpy()
    return np.linalg.lstsq(X, y, rcond=None)[0]


def apply(q: pl.DataFrame, cols: list[str], b: np.ndarray) -> np.ndarray:
    return q["proj"].to_numpy() + _X(q, cols) @ b


def main() -> None:
    d = frame()
    wx = pl.col("w15") | pl.col("w20") | pl.col("rain_o") | pl.col("snow_o") | pl.col("cold")
    print(f"player-weeks {d.height:,} ({FIRST}-{LAST}, weeks 5-17); outdoor {d['indoor'].not_().sum():,}; "
          f"wind known {d['wind_mph'].is_not_null().sum():,}")
    print("\nRaw: actual / proxy projection by weather (ratio of sums; 1.00 = scored as projected)")
    bins = {"indoor": pl.col("indoor"), "calm <10": ~pl.col("indoor") & (pl.col("wind_mph").fill_null(0) < 10),
            "wind 10-14": pl.col("w10"), "wind 15-19": pl.col("w15"), "wind 20+": pl.col("w20"),
            "rain": pl.col("rain_o"), "snow": pl.col("snow_o"), "temp <=25F": pl.col("cold")}
    rows = []
    for name, f in bins.items():
        r = {"weather": name}
        for p in POS:
            q = d.filter(f, pl.col("position") == p)
            r[p] = f"{q['pts'].sum() / max(q['proj'].sum(), 1):.3f} ({q.height})"
        rows.append(r)
    with pl.Config(tbl_rows=20, tbl_width_chars=200, fmt_str_lengths=30):
        print(pl.DataFrame(rows))

    for lo in (FIRST, 2018):
        print(f"\nLeave-one-season-out, test seasons {lo}-{LAST} (fit on all other seasons {FIRST}-{LAST}), "
              f"mean absolute miss; 'wx games' = wind 15+ / rain / snow / <=25F outdoors")
        for vname, cols in VARIANTS.items():
            for p in POS:
                q = d.filter(pl.col("position") == p)
                seas = q["season"].to_numpy()
                base_e, new_e, wxm, betas, better = [], [], [], [], 0
                for s in range(lo, LAST + 1):
                    tr, te = q.filter(pl.col("season") != s), q.filter(pl.col("season") == s)
                    if te.height == 0:
                        continue
                    b, b0 = (fit_t if vname.startswith("C") else fit)(tr, cols), fit(tr, ["one"])
                    betas.append(b[1:])
                    y = te["pts"].to_numpy()
                    e0, e1 = np.abs(apply(te, ["one"], b0) - y), np.abs(apply(te, cols, b) - y)
                    base_e.append(e0); new_e.append(e1); wxm.append(te.select(wx).to_series().to_numpy())
                    better += e1.mean() < e0.mean()
                e0, e1, m = np.concatenate(base_e), np.concatenate(new_e), np.concatenate(wxm)
                bmed = np.median(np.array(betas), axis=0)
                eff = ", ".join(f"{c} {100 * v:+.1f}%" for c, v in zip(cols[1:], bmed))
                print(f"  {vname:<20} {p}: all {e0.mean():.3f} -> {e1.mean():.3f} ({100 * (e1.mean() / e0.mean() - 1):+.2f}%), "
                      f"wx games n={m.sum():,} {e0[m].mean():.3f} -> {e1[m].mean():.3f} "
                      f"({100 * (e1[m].mean() / e0[m].mean() - 1):+.2f}%), better in {better}/{len(betas)} seasons | {eff}")

    print("\nFinal check: fit 2006-2024, test 2025 only (variant C, the production rule)")
    cols = VARIANTS["C production (t>=2)"]
    for p in POS:
        q = d.filter(pl.col("position") == p)
        tr, te = q.filter(pl.col("season") < 2025), q.filter(pl.col("season") == 2025)
        b, b0 = fit_t(tr, cols), fit(tr, ["one"])
        y = te["pts"].to_numpy()
        e0, e1 = np.abs(apply(te, ["one"], b0) - y), np.abs(apply(te, cols, b) - y)
        m = te.select(wx).to_series().to_numpy()
        print(f"  {p}: all {e0.mean():.3f} -> {e1.mean():.3f} ({100 * (e1.mean() / e0.mean() - 1):+.2f}%), "
              f"wx games n={m.sum()} {e0[m].mean() if m.any() else float('nan'):.3f} -> "
              f"{e1[m].mean() if m.any() else float('nan'):.3f}")

    print("\nProduction coefficients, variant C on 2006-2025 (share of projection; 0 = dropped, |t| < 2)")
    for p in POS:
        b = fit_t(d.filter(pl.col("position") == p), cols)
        print(f"  {p}: " + ", ".join(f"{c} {100 * v:+.1f}%" for c, v in zip(cols[1:], b[1:])))
    cols = VARIANTS["B wind+precip+cold"]
    print("\nFull-sample fit, variant B (share of projection, with standard error)")
    for p in POS:
        q = d.filter(pl.col("position") == p)
        X = _X(q, cols)
        y = (q["pts"] - q["proj"]).to_numpy()
        b, *_ = np.linalg.lstsq(X, y, rcond=None)
        resid = y - X @ b
        cov = np.linalg.pinv(X.T @ X) * resid.var()
        se = np.sqrt(np.diag(cov))
        n = [int(q[c].sum()) for c in cols[1:]]
        print(f"  {p}: " + ", ".join(f"{c} {100 * v:+.1f}% +/-{100 * s:.1f} (n={k})"
                                     for c, v, s, k in zip(cols[1:], b[1:], se[1:], n)))


if __name__ == "__main__":
    main()

"""FantasyPros expert consensus rankings (ECR), blended into the weekly and ROS rankings.

Source: dynastyprocess db_fpecr.parquet (free, updated weekly; FantasyPros PPR consensus, weekly snapshots).
ECR is a ranking, not points: within each position the expert order is given the model's own sorted numbers
(same scale, expert order), then blended: (1 - w) x model + w x expert.

Weights from scripts/study_expert_blend.py (Nov 19 2026), leave-one-season-out, SPLIT by direction:
(weight on experts when the model is ABOVE consensus, weight when the model is BELOW consensus).
Backtest: when the model was 2+ PPG above consensus it was closer to the result only 25-44% of the time;
when it was below ("fade"), 50-76%. So the model defers on its buys and keeps its fades.
- weekly (ROS-based weekly model, weeks 10-12, 2021-25): QB -5.0%, RB -3.9%, WR -3.8%, TE -3.2% vs model alone
- ROS after week 10 (2020-25): RB -3.9%, WR -2.8%, TE -3.3%; QB -1.6% to -2.1% across reruns, under the bar: model only
Every position still gets 'expert_pts' so the Edge column can show model vs consensus.
If the feed can't be fetched or is stale, everything stays model-only and the build says so.
"""
from __future__ import annotations

import datetime as dt
import time

import polars as pl
import requests

from .config import DATA

URL = "https://raw.githubusercontent.com/dynastyprocess/data/master/files/db_fpecr.parquet"
CACHE = DATA / "external" / "db_fpecr.parquet"
WEEKLY_W = {"QB": (1.0, 1.0), "RB": (1.0, 0.2), "WR": (1.0, 0.4), "TE": (1.0, 0.0)}
ROS_W = {"QB": (0.0, 0.0), "RB": (0.9, 0.2), "WR": (0.9, 0.0), "TE": (0.4, 1.0)}
EDGE = 2.0  # PPG gap that counts as a real disagreement
MAX_AGE_DAYS = 8  # a snapshot older than this is ignored


def _fetch() -> pl.DataFrame | None:
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    if not CACHE.exists() or time.time() - CACHE.stat().st_mtime > 12 * 3600:
        try:
            r = requests.get(URL, timeout=60)
            r.raise_for_status()
            CACHE.write_bytes(r.content)
        except Exception as e:  # keep an older copy if there is one
            print(f"expert feed fetch failed: {e}")
    if not CACHE.exists():
        return None
    return pl.read_parquet(CACHE)


def _ids() -> tuple[pl.DataFrame, pl.DataFrame]:
    ids = (pl.read_parquet(DATA / "processed" / "player_seasons.parquet").sort("season")
           .select("player_id", "yahoo_id", "merge_name", "position").unique(["player_id"], keep="last"))
    yid = ids.drop_nulls("yahoo_id").unique("yahoo_id").select("yahoo_id", pl.col("player_id").alias("pid_y"))
    nm = (ids.group_by("merge_name", "position").agg(pl.col("player_id").first().alias("pid_n"), pl.len().alias("k"))
          .filter(pl.col("k") == 1).drop("k"))
    return yid, nm


def latest(kind: str, as_of: dt.date | None = None, week_sunday: dt.date | None = None) -> tuple[pl.DataFrame | None, str]:
    """kind 'weekly' or 'ros'. Returns (player_id, position, ecr) for the newest snapshot, and a note.
    Weekly needs week_sunday: only a snapshot from the 6 days before that Sunday is for that week's games
    (FantasyPros snapshots land on Fridays, so a Tuesday build is model-only and a Saturday build is blended)."""
    raw = _fetch()
    if raw is None:
        return None, "expert feed unavailable: model only"
    as_of = as_of or dt.date.today()
    raw = raw.with_columns(pl.col("scrape_date").str.to_date()).filter(pl.col("pos").is_in(["QB", "RB", "WR", "TE"]),
                                                                       pl.col("scrape_date") <= as_of)
    if kind == "weekly":
        e = raw.filter(pl.col("page_type").str.starts_with("weekly-"), pl.col("ecr_type") == "wp")
    else:
        e = raw.filter(pl.col("fp_page").str.contains("/ros-"), pl.col("ecr_type") == "rp")
    if e.is_empty():
        return None, f"no {kind} expert snapshot: model only"
    d = e["scrape_date"].max()
    if kind == "weekly" and (week_sunday is None or not 0 <= (week_sunday - d).days <= 6):
        return None, f"no weekly expert snapshot for this week yet (newest {d}): model only"
    if (as_of - d).days > MAX_AGE_DAYS:
        return None, f"{kind} expert snapshot {d} is stale: model only"
    yid, nm = _ids()
    e = (e.filter(pl.col("scrape_date") == d).join(yid, on="yahoo_id", how="left")
         .with_columns(pl.col("mergename").str.to_lowercase().str.replace_all(r"[.'’]", "")
                       .str.replace_all(r"\s+(jr|sr|ii|iii|iv)$", "").alias("mn"))
         .join(nm, left_on=["mn", "pos"], right_on=["merge_name", "position"], how="left")
         .with_columns(pl.coalesce("pid_y", "pid_n").alias("player_id")).drop_nulls("player_id")
         .sort("ecr").unique("player_id", keep="first").select("player_id", pl.col("pos").alias("position"), "ecr"))
    return e, f"{kind} expert consensus {d} ({e.height} players)"


def blend(df: pl.DataFrame, col: str, weights: dict, ecr: pl.DataFrame | None, eligible: pl.Expr | None = None) -> pl.DataFrame:
    """Blend df[col] with the expert order. Adds 'expert_pts' (null where not blended); rewrites col."""
    if ecr is None:
        return df.with_columns(pl.lit(None, dtype=pl.Float64).alias("expert_pts"))
    ok = pl.col("position").is_in(list(weights)) & pl.col("ecr").is_not_null()
    if eligible is not None:
        ok = ok & eligible
    d = df.join(ecr.select("player_id", "ecr"), on="player_id", how="left").with_row_index("_i")
    pool = d.filter(ok)
    by_ecr = pool.sort("position", "ecr").with_columns(pl.int_range(pl.len()).over("position").alias("_r")).select("_i", "position", "_r")
    by_val = (pool.sort(["position", col], descending=[False, True]).with_columns(pl.int_range(pl.len()).over("position").alias("_r"))
              .select("position", "_r", pl.col(col).alias("expert_pts")))
    m = by_ecr.join(by_val, on=["position", "_r"]).select("_i", "expert_pts")
    d = d.join(m, on="_i", how="left")
    up = pl.col("position").replace_strict({k: v[0] for k, v in weights.items()}, default=0.0, return_dtype=pl.Float64)
    dn = pl.col("position").replace_strict({k: v[1] for k, v in weights.items()}, default=0.0, return_dtype=pl.Float64)
    w = pl.when(pl.col(col) > pl.col("expert_pts")).then(up).otherwise(dn)
    d = d.with_columns(pl.when(pl.col("expert_pts").is_not_null())
                       .then((1 - w) * pl.col(col) + w * pl.col("expert_pts")).otherwise(pl.col(col)).alias(col))
    return d.drop("_i", "ecr")


def edge_cols(model: str, consensus: str = "expert_pts") -> list[pl.Expr]:
    """Model (before blend) vs consensus, and a flag: Fade = model 2+ below (historically right 50-76%),
    Model high = 2+ above (historically right only 25-44%; the blend mostly defers to consensus there)."""
    gap = pl.col(model) - pl.col(consensus)
    return [pl.col(consensus).round(1).alias("Consensus"), gap.round(1).alias("Model - Consensus"),
            pl.when(gap <= -EDGE).then(pl.lit("Fade")).when(gap >= EDGE).then(pl.lit("Model high")).otherwise(pl.lit("")).alias("Edge")]


def save_week_snapshot(week: int, week_sunday: dt.date, season: int = 2026) -> str:
    """Save this week's FantasyPros weekly consensus (all positions, PPR pages) to the project folder's
    inputs/expert/fantasypros_ecr_ppr_<season>wk<week>.csv, so sessions find it there (Dec 6 2026: a session called
    FantasyPros missing because the consensus only lived inside the model build). Same columns as the files saved by hand.
    Returns a one-line note; never raises."""
    from . import state
    try:
        raw = _fetch()
        if raw is None or not state.mounted():
            return "FantasyPros snapshot not saved (feed or project folder unavailable)"
        raw = raw.with_columns(pl.col("scrape_date").str.to_date())
        e = raw.filter(pl.col("page_type").str.starts_with("weekly-"), pl.col("ecr_type") == "wp",
                       pl.col("scrape_date") <= week_sunday)
        if e.is_empty():
            return "no FantasyPros weekly snapshot to save"
        d = e["scrape_date"].max()
        if not 0 <= (week_sunday - d).days <= 6:
            return f"FantasyPros weekly snapshot for week {week} not out yet (newest {d})"
        out = state.PF / "inputs" / "expert" / f"fantasypros_ecr_ppr_{season}wk{week}.csv"
        if out.exists() and str(d) in out.read_text()[:4000]:
            return f"FantasyPros week {week} snapshot ({d}) already saved: {out.name}"
        cols = [c for c in ("player", "pos", "team", "ecr", "sd", "best", "worst", "fp_page", "scrape_date") if c in e.columns]
        e.filter(pl.col("scrape_date") == d).sort("pos", "ecr").select(cols).write_csv(out)
        state.log("fantasypros_snapshot", week, outputs=[out], note=f"dynastyprocess db_fpecr scrape {d}")
        return f"FantasyPros week {week} snapshot ({d}) saved: {out.name}"
    except Exception as ex:  # noqa: BLE001
        return f"FantasyPros snapshot not saved: {ex}"


# ---------------------------------------------------------------------------------------------------------------------
# Multi-expert blend (Dec 7 2026, scripts/study_multi_expert.py). Scott's pasted weekly files (Footballguys, Yahoo,
# RotoBaller) join the FantasyPros consensus. Each source is put on the model's scale (its order within position, the
# model's sorted numbers for the players it covers), the experts are averaged with EQUAL weights (accuracy weights fitted
# on weeks 11-13 never beat equal weights held out), and the model counts only when it is BELOW that average:
#   model above the experts -> Wk Proj = expert average (model high was closer only 41% of the time, 56 cases)
#   model below            -> 25% model + 75% expert average (fades closer 52%)
# Backtest weeks 11-13 2026, Burbs, 552 player-weeks, each week held out: model 5.35, model+FP blend 5.26, this 5.23
# (-2.1% vs model, -0.5% vs the old blend); head-to-head it beats FantasyPros -1.2%, Footballguys -1.4%, RotoBaller -0.9%
# on their own players and ties Yahoo (+0.3%) on Yahoo's. Used when 2+ sources cover the week; else the FP-only blend above.
MULTI_MODEL_W = {"up": 0.0, "down": 0.25}  # model's share when it is above / below the expert average
SOURCE_LABEL = {"fp": "FantasyPros", "fbg": "Footballguys", "yahoo": "Yahoo", "rotoballer": "RotoBaller"}

import glob as _glob
import re as _re


def norm_name(s) -> str:
    return _re.sub(r"[^a-z]", "", _re.sub(r"\b(jr|sr|ii|iii|iv|v)\b\.?", "", str(s).lower()))


def _opp_ok(team: str, opp_txt, opp_of: dict) -> bool | None:
    """True/False if the file's opponent text matches this week's schedule, None if it can't be read."""
    if opp_of is None or not isinstance(opp_txt, str) or not opp_txt.strip():
        return None
    o = _re.sub(r"^(@|v|vs\.?)\s*", "", opp_txt.strip(), flags=_re.I).upper().replace("JAC", "JAX").replace("LAR", "LA")
    want = opp_of.get(str(team).upper().replace("JAC", "JAX").replace("LAR", "LA"))
    return None if want is None else o == want


def load_week_files(week: int, league: str, opp_of: dict | None = None, season: int = 2026, folder=None) -> tuple[dict, list[str]]:
    """Scott's pasted expert files for this NFL week -> {source: DataFrame(k, pos, val)} (val: higher = better) and notes.
    Files whose opponents don't match this week's schedule (20%+ of checkable rows) are skipped, never guessed."""
    import pandas as pd
    from . import state
    folder = folder or (state.PF / "inputs" / "expert")
    out, notes = {}, []
    if not folder.is_dir():
        return out, ["expert folder not available"]
    P = f"{folder}/"

    def check(name, df, team_col, opp_col):
        if opp_col not in df.columns or team_col not in df.columns:
            return True
        ok = [x for x in (_opp_ok(t, o, opp_of) for t, o in zip(df[team_col], df[opp_col])) if x is not None]
        if ok and sum(ok) / len(ok) < 0.8:
            notes.append(f"{name}: opponents don't match week {week} ({sum(ok)}/{len(ok)}), skipped")
            return False
        return True

    def pick(pat):  # this league's file; else the other league's (only the order is used, put on this league's scale)
        for lg in (league, "burbs" if league == "cbs" else "cbs"):
            hit = _glob.glob(pat.format(lg=lg))
            if hit:
                if lg != league:
                    notes.append(f"{pat.split('/')[-1].split('_')[0]}: using the {lg} file (order only)")
                return hit
        return []

    fs = [f for f in pick(f"{P}fbg_weekly_{season}wk{week}_*_{{lg}}.csv") if _re.search(r"_(qb|rb|wr|te)_", f)]
    if fs:
        f = pd.concat([pd.read_csv(x).assign(pos=_re.search(r"_(qb|rb|wr|te)_", x).group(1).upper()) for x in fs])
        if check("Footballguys", f, "Team", "Matchup"):
            out["fbg"] = pd.DataFrame({"k": f.Player.map(norm_name), "pos": f.pos, "val": f.Points.astype(float)})
            notes.append(f"Footballguys: {len(f)} players ({len(fs)} files)")
    ys = pick(f"{P}yahoo_weekly_{season}wk{week}_{{lg}}.csv")
    if ys:
        y = pd.read_csv(ys[0]); y = y[y.yahoo_pts > 0]
        if "game" in y.columns:  # "Sun 1:00 pm @ Atl"
            y = y.assign(_opp=y.game.astype(str).str.extract(r"(?:@|vs)\s*(\w+)\s*$")[0])
        if check("Yahoo", y, "nfl", "_opp"):
            out["yahoo"] = pd.DataFrame({"k": y.player.map(norm_name), "pos": y.pos, "val": y.yahoo_pts.astype(float)})
            notes.append(f"Yahoo: {len(y)} players")
    rb = []
    for p in ("qb", "rb", "wr", "te"):  # position pages only: the overall list's opponent column can be next week's
        for x in _glob.glob(f"{P}rotoballer_weekly_{p}_rank_{season}wk{week}.csv"):
            r = pd.read_csv(x)
            rb.append(pd.DataFrame({"k": r.Player.map(norm_name), "pos": p.upper(), "val": -r.Rank.astype(float)}))
    if not rb:
        for x in _glob.glob(f"{P}rotoballer_weekly_ppr_{season}wk{week}.csv"):
            r = pd.read_csv(x)
            rk = "RK" if "RK" in r.columns else "Rank"
            v = (r["PTS"].fillna(0).astype(float) * 1000 if "PTS" in r.columns else 0) - r[rk].astype(float)
            rb.append(pd.DataFrame({"k": r.Player.map(norm_name), "pos": r.Pos, "val": v}))
    if rb:
        out["rotoballer"] = pd.concat(rb).drop_duplicates(["k", "pos"])
        notes.append(f"RotoBaller: {len(out['rotoballer'])} players")
    # Pasted FantasyPros PPR weekly page (Dec 16 2026): used as the FantasyPros source when the Friday ECR feed is not out
    # yet (build_weekly drops it once the feed has the week). Points, PPR only: standard-scoring pastes are saved under
    # another name (fantasypros_weekly_std_*) and never read here.
    for x in _glob.glob(f"{P}fantasypros_weekly_ppr_{season}wk{week}.csv"):
        r = pd.read_csv(x)
        out["fp"] = pd.DataFrame({"k": r.player.map(norm_name), "pos": r.pos, "val": r.fp_pts.astype(float)})
        notes.append(f"FantasyPros (pasted PPR page): {len(r)} players")
    for s in out:
        out[s] = out[s][out[s].pos.isin(["QB", "RB", "WR", "TE"])].drop_duplicates(["k", "pos"])
    return out, notes


def multi_blend(df: pl.DataFrame, col: str, ecr: pl.DataFrame | None, files: dict, eligible: pl.Expr | None = None,
                name_col: str = "player_display_name") -> tuple[pl.DataFrame, str]:
    """Blend df[col] with every available expert source (see MULTI_MODEL_W). Adds expert_pts (the expert average on the
    model's scale), pts_<source> per source and n_experts. Falls back to the FantasyPros-only blend when fewer than 2 cover."""
    srcs = (["fp"] if ecr is not None else []) + list(files)
    if len(srcs) < 2:
        d = blend(df, col, WEEKLY_W, ecr, eligible)
        return d.with_columns(*[pl.lit(None, dtype=pl.Float64).alias(f"pts_{s}") for s in SOURCE_LABEL],
                              pl.lit(None, dtype=pl.Int32).alias("n_experts")), "FantasyPros only (fewer than 2 sources this week)"
    ok = pl.col("position").is_in(["QB", "RB", "WR", "TE"])
    if eligible is not None:
        ok = ok & eligible
    d = df.with_row_index("_i").with_columns(pl.col(name_col).map_elements(norm_name, return_dtype=pl.Utf8).alias("_k"))
    pool = d.filter(ok)
    vals = {}
    if ecr is not None:
        vals["fp"] = pool.join(ecr.select("player_id", pl.col("ecr").neg().alias("v")), on="player_id", how="inner").select("_i", "position", "v", col)
    for s, f in files.items():
        fv = pl.from_pandas(f).rename({"pos": "position", "val": "v"})
        m = pool.join(fv, left_on=["_k", "position"], right_on=["k", "position"], how="inner")
        vals[s] = m.unique("_i").select("_i", "position", "v", col)
    for s, m in vals.items():  # source order within position, the model's sorted numbers for those same players
        by_src = m.sort(["position", "v"], descending=[False, True]).with_columns(pl.int_range(pl.len()).over("position").alias("_r"))
        by_val = m.sort(["position", col], descending=[False, True]).with_columns(pl.int_range(pl.len()).over("position").alias("_r"))
        sc = by_src.select("_i", "position", "_r").join(by_val.select("position", "_r", pl.col(col).alias(f"pts_{s}")), on=["position", "_r"])
        d = d.join(sc.select("_i", f"pts_{s}"), on="_i", how="left")
    for s in SOURCE_LABEL:
        if f"pts_{s}" not in d.columns:
            d = d.with_columns(pl.lit(None, dtype=pl.Float64).alias(f"pts_{s}"))
    pc = [pl.col(f"pts_{s}") for s in SOURCE_LABEL]
    d = d.with_columns(pl.sum_horizontal([c.is_not_null().cast(pl.Int32) for c in pc]).alias("n_experts"))
    d = d.with_columns(pl.when(pl.col("n_experts") > 0).then(pl.sum_horizontal([c.fill_null(0) for c in pc]) / pl.col("n_experts"))
                       .otherwise(None).alias("expert_pts"))
    w = pl.when(pl.col(col) > pl.col("expert_pts")).then(MULTI_MODEL_W["up"]).otherwise(MULTI_MODEL_W["down"])
    d = d.with_columns(pl.when(pl.col("expert_pts").is_not_null()).then(w * pl.col(col) + (1 - w) * pl.col("expert_pts"))
                       .otherwise(pl.col(col)).alias(col))
    cover = ", ".join(f"{SOURCE_LABEL[s]} {d.filter(pl.col(f'pts_{s}').is_not_null()).height}" for s in srcs)
    return d.drop("_i", "_k"), f"multi-expert blend ({cover} players matched)"

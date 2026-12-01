"""Chance a player listed on this week's injury report plays.

Fitted logistic regression on the NFL's final injury reports 2009 through last season (QB/RB/WR/TE with a real role).
Inputs known before kickoff: game status (Questionable / Doubtful / Out), last practice (DNP / Limited / Full),
body part, position, weeks on the report and games missed in his team's previous 8 weeks, weeks in a row on the
report with the same body part, team win % entering the week, week number, games missed last season.

Tested Dec 1 2026 (scripts/study_play_given_status.py, leave-one-season-out, 7,628 player-weeks):
Brier 0.0645 for the old status x practice table -> 0.0599 (-7%), calibrated in every bin.
"""
from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd
import polars as pl

from . import data
from .config import DATA

POS = ["QB", "RB", "WR", "TE"]
FIRST = 2009  # injury reports start 2009
BP = {"knee": "knee", "ankle": "ankle", "hamstring": "hamstring", "foot": "foot", "groin": "groin", "shoulder": "shoulder",
      "concussion": "head", "head": "head", "calf": "calf", "back": "back", "quad": "quad", "rib": "torso", "chest": "torso",
      "hip": "hip", "thigh": "quad"}
REL = {"QB": 12, "RB": 7, "WR": 7, "TE": 5}  # touches over his last 6 games to count as fantasy relevant (training only)
CACHE = DATA / "processed" / "playchance_model.json"


def bp(s) -> str:
    s = str(s).lower()
    return next((v for k, v in BP.items() if k in s), "other")


def _prac(s) -> str:
    s = str(s or "")
    return "DNP" if s.startswith("Did Not") else "Lim" if s.startswith("Limited") else "Full" if s.startswith("Full") else "none"


def _context(seasons: list[int]):
    """Report rows (one per player-week) plus the lookups the history features need."""
    pw = pl.read_parquet(DATA / "processed" / "player_weeks.parquet").filter(
        pl.col("season").is_in(seasons), pl.col("position").is_in(POS)).to_pandas()
    played = set(map(tuple, pw[["season", "week", "player_id"]].values))
    sch = data.schedules(seasons).filter(pl.col("game_type") == "REG").to_pandas()
    home = sch[["season", "week", "home_team", "home_score", "away_score"]].set_axis(["season", "week", "team", "pf", "pa"], axis=1)
    away = sch[["season", "week", "away_team", "away_score", "home_score"]].set_axis(["season", "week", "team", "pf", "pa"], axis=1)
    tw = pd.concat([home, away]).sort_values(["season", "team", "week"])
    tw["win"] = np.where(tw.pf.isna(), np.nan, (tw.pf > tw.pa) + 0.5 * (tw.pf == tw.pa))
    tw["gp"] = tw.groupby(["season", "team"]).win.transform(lambda s: s.shift().notna().cumsum())
    tw["w_before"] = tw.groupby(["season", "team"]).win.transform(lambda s: s.shift().cumsum())
    tw["team_win"] = (tw.w_before / tw.gp).where(tw.gp > 0, 0.5)
    inj = (data.injuries(seasons).filter(pl.col("game_type") == "REG", pl.col("position").is_in(POS)).to_pandas()
           .rename(columns={"gsis_id": "player_id"}).drop_duplicates(["season", "week", "player_id"], keep="last"))
    inj["gs"] = inj.report_status.fillna("none").where(inj.report_status.isin(["Questionable", "Doubtful", "Out"]), "none")
    inj["pr"] = inj.practice_status.map(_prac)
    inj["inj"] = inj.report_primary_injury.fillna(inj.practice_primary_injury).map(bp)
    rep = set(map(tuple, inj[(inj.gs != "none") | (inj.pr != "none")][["season", "week", "player_id"]].values))
    bpmap = {(r.season, r.week, r.player_id): r.inj for r in inj.itertuples()}
    g = pw.groupby(["player_id", "season"]).size().rename("gp_last").reset_index()
    g["season"] += 1
    return pw, played, tw[["season", "week", "team", "team_win"]], inj, rep, bpmap, g


def _history(df: pd.DataFrame, played, rep, bpmap, g) -> pd.DataFrame:
    def hist(r):
        keys = [(r.season, r.week - k, r.player_id) for k in range(1, 9)]
        return sum(k in rep for k in keys), sum(k in rep and k not in played for k in keys)
    h = [hist(r) for r in df.itertuples()]
    df["on8"] = [a for a, _ in h]
    df["miss8"] = [b for _, b in h]

    def streak(r):
        k = 1
        while bpmap.get((r.season, r.week - k, r.player_id)) == r.inj and k < 8:
            k += 1
        return k - 1
    df["streak"] = [streak(r) for r in df.itertuples()]
    df = df.merge(g, on=["player_id", "season"], how="left")
    df["gp_last"] = df.gp_last.fillna(17)
    return df


def _design(df: pd.DataFrame, cols: list[str] | None = None) -> pd.DataFrame:
    X = pd.concat([pd.get_dummies(df.gs, prefix="gs"), pd.get_dummies(df.pr, prefix="pr"), pd.get_dummies(df.inj, prefix="inj"),
                   pd.get_dummies(df.position, prefix="pos"),
                   df[["on8", "miss8", "streak", "team_win", "week"]].astype(float),
                   (17 - df.gp_last).clip(lower=0).rename("missed_last_yr").astype(float)], axis=1).astype(float)
    return X if cols is None else X.reindex(columns=cols, fill_value=0.0)


def training_frame(last: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Historical rows (FIRST..last) and their design matrix, same sample as the Dec 1 2026 test."""
    seasons = list(range(FIRST, last + 1))
    pw, played, tw, inj, rep, bpmap, g = _context(seasons)
    inj = inj.merge(tw, on=["season", "week", "team"], how="inner")
    inj["played"] = [(s, w, p) in played for s, w, p in zip(inj.season, inj.week, inj.player_id)]
    inj = _history(inj, played, rep, bpmap, g)
    pw = pw.sort_values(["player_id", "season", "week"])
    pw["touch"] = np.where(pw.position == "RB", pw.carries.fillna(0) + pw.targets.fillna(0),
                           pw.targets.fillna(0) + pw.attempts.fillna(0) * 0.3)
    pw["t6"] = pw.groupby(["player_id", "season"]).touch.transform(lambda s: s.rolling(6, min_periods=1).mean())
    a = pw[["player_id", "season", "week", "t6"]].rename(columns={"week": "wk_a"})
    for c, s in (("week", inj), ("season", inj), ("wk_a", a), ("season", a)):
        s[c] = s[c].astype("int64")
    rel = pd.merge_asof(inj.sort_values("week"), a.sort_values("wk_a"), left_on="week", right_on="wk_a",
                        by=["player_id", "season"], allow_exact_matches=False)
    rel = rel[rel.t6.fillna(0) >= rel.position.map(REL)]
    rel = rel[(rel.gs != "none") | (rel.pr != "none")].reset_index(drop=True)
    return rel, _design(rel)


def model(season: int) -> dict:
    """Coefficients fitted on FIRST..season-1, cached in data/processed."""
    try:
        m = json.loads(CACHE.read_text())
        if m.get("last") == season - 1:
            return m
    except (OSError, ValueError):
        pass
    from sklearn.linear_model import LogisticRegression
    rel, X = training_frame(season - 1)
    lr = LogisticRegression(C=0.5, max_iter=2000).fit(X, rel.played)
    m = {"last": season - 1, "n": int(len(rel)), "cols": list(X.columns),
         "coef": [float(c) for c in lr.coef_[0]], "intercept": float(lr.intercept_[0])}
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    CACHE.write_text(json.dumps(m))
    return m


def _parse_news(news: str) -> tuple[str, str, str]:
    """Game status, last practice and body part from a weekly-file news string, e.g.
    'Questionable, est. return Dec 7 (ankle, official report, limited last practice)'."""
    n = news or ""
    gs = next((s for s in ("Questionable", "Doubtful", "Out") if n.startswith(s)), "none")
    low = n.lower()
    pr = ("DNP" if re.search(r"\bdnp\b|did not practice|didn't practice|did not participate", low)
          else "Lim" if re.search(r"limited (last )?practice|limited participa|limited in practice", low)
          else "Full" if re.search(r"full (last )?practice|full participa|fully participated", low) else "none")
    # news blurbs name the injury in parentheses after the player, "Beck (back) will start"; the official-report note
    # leads with it, "(ankle, official report"; otherwise scan the text without "head coach" (not a head injury)
    tags = [t for t in re.findall(r"\(([a-z ]+?)[,)]", low) if bp(t) != "other"]
    return gs, pr, bp(tags[0]) if tags else bp(re.sub(r"head coach", "", low))


def predict(season: int, week: int, rows: pl.DataFrame) -> pl.DataFrame:
    """rows: player_id, position, team, news. Returns player_id, p_play (null for players the model does not cover).
    Uses this week's official report row when it is out; otherwise the status / practice / body part in the news text."""
    rows = rows.filter(pl.col("position").is_in(POS)).select("player_id", "position", "team", pl.col("news").fill_null(""))
    if rows.is_empty():
        return pl.DataFrame(schema={"player_id": pl.Utf8, "p_play": pl.Float64})
    m = model(season)
    pw, played, tw, inj, rep, bpmap, g = _context([season - 1, season])
    cur = inj[(inj.season == season) & (inj.week == week)].set_index("player_id")
    df = rows.to_pandas()
    parsed = [_parse_news(n) for n in df.news]
    df["gs"] = [p[0] for p in parsed]
    df["pr"] = [p[1] for p in parsed]
    df["inj"] = [p[2] for p in parsed]
    for i, pid in enumerate(df.player_id):
        if pid in cur.index and (cur.at[pid, "gs"] != "none" or cur.at[pid, "pr"] != "none"):
            r = cur.loc[pid]
            if r.gs != "none":
                df.loc[i, "gs"] = r.gs
            if r.pr != "none":
                df.loc[i, "pr"] = r.pr
            if r.inj != "other":
                df.loc[i, "inj"] = r.inj
    df["season"], df["week"] = season, week
    df = df.merge(tw[tw.season == season], on=["season", "week", "team"], how="left")
    df["team_win"] = df.team_win.fillna(0.5)
    df = _history(df, played, rep, bpmap, g)
    X = _design(df, m["cols"])
    z = X.values @ np.array(m["coef"]) + m["intercept"]
    df["p_play"] = 1 / (1 + np.exp(-z))
    return pl.from_pandas(df[["player_id", "p_play"]])

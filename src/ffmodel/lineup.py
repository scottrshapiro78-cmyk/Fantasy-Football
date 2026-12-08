"""Teammates out this week: lead RB, top two WRs, top TE and the starting offensive line (left tackle named).

Who counts as a starter is decided from the team's games so far this season (same rules as the Dec 6 2026 study,
scripts/study_teammate_out.py; each must have played 2+ of the team's last 3 games, so long absences are left to the
rest-of-season numbers):
  RB1 = most carries + targets a game (10+), WR1 / WR2 = most / second-most targets a game (5+ / 4+),
  TE1 = most targets a game (3+), OL = the 5 linemen with the most offensive snaps (nflverse snap counts),
  LT = the lineman most often listed first-team left tackle on this season's depth charts.
Out = Out / Doubtful / IR / PUP / suspended on this week's NFL injury report (nflverse) or Sleeper's live status.
Questionable is listed in the text but not counted as out.

Tested effect (2006-2025, weeks 5-17, beyond the model's matchup and betting-line terms; share of his projection):
  QB: none. Missing RB1 / WR1 / WR2 / TE1 / linemen did not move QB scoring beyond what the betting line already
      priced (every term |t| < 2 or the wrong sign).
  WR: WR2 out +7.9%, TE1 out +3.6%, 2+ OL starters out -5.7%, LT out -4.3%.
  RB: 2+ OL starters out -5.5%.
  TE: nothing new (the WR1-out +0.9 bump is already in Teammate Out Adj).
  These cut the leave-one-season-out miss by 0.2% or less on all player-weeks (0.3% on the affected ones): under the
  rule 5 bar of 2%. Scott chose on Dec 6 2026 to add it to Wk Proj anyway (approved exception, like weather), so
  LINEUP_IN_PROJ is True. Re-test in the January rerun.
"""
from __future__ import annotations

import json
import re
import urllib.request
from collections import Counter

import polars as pl

from . import data
from .config import DATA

LINEUP_IN_PROJ = True  # Scott's Dec 6 2026 call: rule 5 exception, like weather
EFFECT = {"QB": {}, "RB": {"ol2": -0.055}, "WR": {"wr2": 0.079, "te1": 0.036, "ol2": -0.057, "lt": -0.043}, "TE": {}}
LEAD = {"RB1": ("RB", 0, 10.0), "WR1": ("WR", 0, 5.0), "WR2": ("WR", 1, 4.0), "TE1": ("TE", 0, 3.0)}
OLPOS = ["T", "G", "C", "OL", "OT", "OG"]
OUT = {"out", "doubtful", "ir", "pup", "sus", "suspended", "injured reserve", "nfi", "cov"}
SLEEPER_URL = "https://api.sleeper.app/v1/players/nfl"
FIX = {"JAC": "JAX", "LAR": "LA", "WSH": "WAS"}


def _norm(s) -> str:
    s = re.sub(r"\b(jr|sr|ii|iii|iv|v)\b\.?", "", str(s).lower())
    return re.sub(r"[^a-z]", "", s)


def _short(name: str) -> str:
    p = str(name).split(" ")
    return f"{p[0][0]}. {' '.join(p[1:])}" if len(p) > 1 else name


def report(season: int, week: int) -> tuple[dict, str]:
    """(team, normalized name) -> status text, from the NFL report (nflverse) and Sleeper. Second value: sources."""
    st, src = {}, []
    try:
        inj = data.injuries([season], refresh_current=True).filter(pl.col("week") == week, pl.col("report_status").is_not_null())
        for t, n, s in inj.select("team", "full_name", "report_status").iter_rows():
            st[(FIX.get(t, t), _norm(n))] = s
        src.append(f"NFL injury report week {week} (nflverse, {inj.height} listed)")
    except Exception as e:  # noqa: BLE001
        src.append(f"NFL injury report unavailable ({type(e).__name__})")
    try:
        with urllib.request.urlopen(SLEEPER_URL, timeout=30) as r:
            pl_ = json.load(r)
        k = 0
        for v in pl_.values():
            s, t = v.get("injury_status"), v.get("team")
            if s and t:
                key = (FIX.get(t, t), _norm(v.get("full_name") or ""))
                if str(s).lower() in OUT or key not in st:  # Sleeper's IR / Out beats an older report line
                    st[key] = s
                k += 1
        src.append(f"Sleeper live status ({k} tagged)")
    except Exception as e:  # noqa: BLE001
        src.append(f"Sleeper unavailable ({type(e).__name__})")
    return st, "; ".join(src)


def starters(season: int, thru: int) -> pl.DataFrame:
    """team, role (RB1/WR1/WR2/TE1/OL/LT), player name, position. From games through week `thru`."""
    w = (pl.read_parquet(DATA / "processed" / "player_weeks.parquet")
         .filter(pl.col("season") == season, pl.col("week") <= thru, pl.col("position").is_in(["RB", "WR", "TE"]))
         .with_columns((pl.col("carries").fill_null(0) + pl.col("targets").fill_null(0)).alias("opp"),
                       pl.col("targets").fill_null(0).alias("tg")).to_pandas())
    rows = []
    tw = w.groupby("team").week.apply(lambda s: sorted(set(s))).to_dict()
    for team, g in w.groupby("team"):
        last3 = tw[team][-3:]
        n3 = g[g.week.isin(last3)].groupby("player_id").size()
        fresh = set(n3[n3 >= 2].index)
        for role, (pos, k, mn) in LEAD.items():
            col = "opp" if pos == "RB" else "tg"
            pg = g[(g.position == pos) & g.player_id.isin(fresh)].groupby(["player_id", "player_display_name"])[col].mean()
            pg = pg.sort_values(ascending=False)
            if len(pg) > k and pg.iloc[k] >= mn:
                rows.append({"team": team, "role": role, "name": pg.index[k][1], "pos": pos})
    sn = (data.snap_counts([season], refresh_current=True)
          .filter(pl.col("game_type") == "REG", pl.col("week") <= thru, pl.col("position").is_in(OLPOS))
          .select("week", "team", "player", "position", pl.col("offense_snaps").cast(pl.Float64)).to_pandas())
    sn["team"] = sn.team.replace(FIX)
    dc = data.depth_charts([season], refresh_current=True)[0].to_pandas()
    lt = dc[(dc.pos_abb == "LT") & (dc.pos_rank == 1)] if "pos_abb" in dc.columns else dc.iloc[0:0]
    for team, g in sn.groupby("team"):
        wks = sorted(g.week.unique())[-3:]
        n3 = g[g.week.isin(wks) & (g.offense_snaps > 0)].groupby("player").size()
        fresh = set(n3[n3 >= 2].index)
        top = g[g.player.isin(fresh)].groupby(["player", "position"]).offense_snaps.sum().sort_values(ascending=False).head(5)
        for (nm, ps), _ in top.items():
            rows.append({"team": team, "role": "OL", "name": nm, "pos": ps})
        c = Counter(_norm(x) for x in lt[lt.team.replace(FIX) == team].player_name)
        cand = [nm for nm in fresh if _norm(nm) in c]
        if cand:
            rows.append({"team": team, "role": "LT", "name": max(cand, key=lambda x: c[_norm(x)]), "pos": "T"})
    return pl.DataFrame(rows)


def team_flags(season: int, week: int) -> tuple[pl.DataFrame, str]:
    """Per team: who is out this week and the tested flags. Columns: team, lineup_out (text), wr2, te1, rb1, wr1,
    ol_out (count of OL starters out), lt, plus out_names (normalized) so a player is never 'missing himself'."""
    st, src = report(season, week)
    s = starters(season, week - 1)
    if s.is_empty():
        return pl.DataFrame(), src
    s = s.with_columns(pl.struct("team", "name").map_elements(
        lambda r: st.get((r["team"], _norm(r["name"])), ""), return_dtype=pl.Utf8).alias("status"))
    s = s.with_columns(pl.col("status").str.to_lowercase().is_in(list(OUT)).alias("out"))
    rows = []
    for team, g in s.group_by("team"):
        team = team[0]
        r = {"team": team, "ol_out": int(g.filter(pl.col("role") == "OL")["out"].sum())}
        for role in ["RB1", "WR1", "WR2", "TE1", "LT"]:
            x = g.filter(pl.col("role") == role)
            r[role.lower()] = bool(x["out"].any()) if x.height else False
            r[role.lower() + "_name"] = _norm(x["name"][0]) if x.height else ""
        txt = []
        for role in ["RB1", "WR1", "WR2", "TE1"]:
            for nm, stt in g.filter(pl.col("role") == role, pl.col("status") != "").select("name", "status").iter_rows():
                txt.append(f"{role} {_short(nm)} ({stt})")
        ltn = g.filter(pl.col("role") == "LT")["name"].to_list()
        for nm, ps, stt in g.filter(pl.col("role") == "OL", pl.col("status") != "").select("name", "pos", "status").iter_rows():
            txt.append(f"{'LT' if nm in ltn else 'OL'} {_short(nm)} ({stt})")
        if ltn and not g.filter(pl.col("role") == "LT", pl.col("status") != "").height:
            txt.append(f"LT {_short(ltn[0])} not on report")
        r["lineup_out"] = ", ".join(txt)
        rows.append(r)
    return pl.DataFrame(rows), src


def share(position: str, r: dict, me: str = "") -> float:
    """Tested share of his projection for this team's absences (0 when nothing applies). `me` = his normalized name."""
    e = EFFECT.get(position, {})
    f = {"wr2": r.get("wr2") and r.get("wr2_name") != me, "te1": r.get("te1") and r.get("te1_name") != me,
         "ol2": (r.get("ol_out") or 0) >= 2, "lt": r.get("lt")}
    return sum(v for k, v in e.items() if f.get(k))


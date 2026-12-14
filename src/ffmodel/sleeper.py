"""Sleeper weekly projections (free, api.sleeper.app; Sleeper's numbers come from Rotowire), scored for each league.

Added Dec 14 2026 as a fifth outside source. It is shown and graded next to FantasyPros, Footballguys, Yahoo and
RotoBaller, but it is NOT in the Wk Proj blend: under the 2% rule it goes in only after a backtest earns it and Scott approves.

Sleeper serves each stat component (pass yards, receptions, ...), so its projection is scored with the same league
settings as the model (config/leagues.yaml). Caution: Sleeper rewrites a week's rows after the games
(`last_modified` is later than kickoff), so a past week pulled later may not be what it showed before kickoff.
Grade only from a file saved before kickoff, or say the file was pulled late.
"""
from __future__ import annotations

import datetime as dt
import json
import urllib.request

import pandas as pd

from .config import ROOT

URL = ("https://api.sleeper.app/projections/nfl/{season}/{week}?season_type=regular"
       "&position%5B%5D=QB&position%5B%5D=RB&position%5B%5D=WR&position%5B%5D=TE&position%5B%5D=K")
POS = ["QB", "RB", "WR", "TE", "K"]

# league component -> Sleeper stat keys (summed)
MAP = {
    "pass_yd": ["pass_yd"], "pass_td": ["pass_td"], "pass_int": ["pass_int"],
    "rush_yd": ["rush_yd"], "rush_td": ["rush_td"],
    "rec": ["rec"], "rec_yd": ["rec_yd"], "rec_td": ["rec_td"],
    "return_yd": ["pr_yd", "def_kr_yd"], "return_td": ["pr_td", "def_kr_td"],
    "two_pt": ["pass_2pt", "rush_2pt", "rec_2pt"], "fumble_lost": ["fum_lost"],
    "fg_0_19": ["fgm_0_19"], "fg_20_29": ["fgm_20_29"], "fg_30_39": ["fgm_30_39"],
    "fg_40_49": ["fgm_40_49"], "fg_50_plus": ["fgm_50p"], "pat_made": ["xpm"], "pat_missed": ["xpmiss"],
}


def fetch(week: int, season: int = 2026) -> list[dict]:
    req = urllib.request.Request(URL.format(season=season, week=week), headers={"User-Agent": "ffmodel"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)


def _scoring() -> dict:
    import yaml
    cfg = yaml.safe_load(open(ROOT / "config" / "leagues.yaml"))
    return {lg: cfg[lg]["scoring"] for lg in ("burbs", "cbs")}


def to_frame(rows: list[dict], week: int) -> pd.DataFrame:
    sc = _scoring()
    out = []
    for x in rows:
        p = x.get("player") or {}
        pos = p.get("position")
        s = x.get("stats") or {}
        if pos not in POS or not s or s.get("gp", 1) == 0 and not s.get("pts_ppr"):
            continue
        comp = {k: sum(float(s.get(c) or 0) for c in cols) for k, cols in MAP.items()}
        r = {"sleeper_id": str(x.get("player_id")), "player": f"{p.get('first_name', '')} {p.get('last_name', '')}".strip(),
             "pos": pos, "team": x.get("team"), "opp": x.get("opponent"), "week": week, "game_date": x.get("date"),
             "pts_ppr_sleeper": s.get("pts_ppr"), "injury_status": p.get("injury_status"),
             "last_modified_utc": dt.datetime.fromtimestamp((x.get("last_modified") or 0) / 1000, dt.timezone.utc).strftime("%Y-%m-%d %H:%M")}
        for lg, w in sc.items():
            r[f"pts_{lg}"] = round(sum(comp[k] * float(v) for k, v in w.items() if k in comp), 2)
        out.append(r)
    d = pd.DataFrame(out)
    return d[(d.pts_burbs > 0) | (d.pts_cbs > 0)].sort_values("pts_burbs", ascending=False)


def add_gsis(d: pd.DataFrame) -> pd.DataFrame:
    from . import ids
    cw = ids.crosswalk().select("gsis_id", "sleeper_id").to_pandas().dropna()
    cw["sleeper_id"] = cw.sleeper_id.astype(str).str.replace(r"\.0$", "", regex=True)
    return d.merge(cw.rename(columns={"gsis_id": "player_id"}), on="sleeper_id", how="left")


def save_week(week: int, folder: str, season: int = 2026) -> str:
    d = add_gsis(to_frame(fetch(week, season), week))
    d["pulled_utc"] = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M")
    path = f"{folder}/sleeper_weekly_{season}wk{week}.csv"
    d.to_csv(path, index=False)
    return path

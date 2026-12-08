"""Live betting lines (spread and over/under) per game from ESPN's public scoreboard feed (Dec 6 2026, Scott: "pull live
betting lines").

Source: https://site.api.espn.com/apis/site/v2/sports/football/nfl/scoreboard?seasontype=2&week=<W>&dates=<season>
(free, no key). Each game carries its sportsbook partner's current line (DraftKings as of Dec 2026) and the opening line.
Verified Dec 6 2026 for weeks 13 and 14: spread, over/under and open lines present for every scheduled game; ESPN drops
the odds once a game is final.

Conventions: spread_line follows nflverse (home team's expected margin: + = home favoured), so it drops straight into
the schedule columns build_weekly.py already uses. Implied points: home (total + spread) / 2, away (total - spread) / 2.

Nothing is filled in by guess. For each game, in order:
  1. the live ESPN line (source "ESPN/<book>", fetch time);
  2. the last line logged before kickoff (data/tracking/lines_log_<season>.csv) when ESPN no longer shows one
     (game started or final);
  3. the nflverse schedule line (source "nflverse schedule"), which is what the model used before this module.
A game with only a spread or only a total keeps the nflverse value for the missing half and says so in its note.

Every fetch is snapshotted to data/input/lines_<season>_wk<week>.csv, and each line that changed since the last logged
value for that game is appended to data/tracking/lines_log_<season>.csv (the line-move log).
Player props are out of scope (would need a paid odds API).
"""
from __future__ import annotations

import csv
import datetime as dt
import json
import re
import urllib.request
from zoneinfo import ZoneInfo

from .config import DATA

ET = ZoneInfo("America/New_York")
ESPN_FIX = {"WSH": "WAS", "LAR": "LA", "JAC": "JAX"}
UA = {"User-Agent": "ffmodel/1.0"}
URL = "https://site.api.espn.com/apis/site/v2/sports/football/nfl/scoreboard?seasontype=2&week={week}&dates={season}"
FIELDS = ["week", "game_id", "home_team", "away_team", "kickoff", "status", "spread_line", "total_line",
          "open_spread_line", "open_total_line", "details", "home_implied", "away_implied", "source", "fetched", "note"]
LOG_FIELDS = ["fetched", "week", "home_team", "away_team", "kickoff", "spread_line", "total_line", "home_implied",
              "away_implied", "prev_spread_line", "prev_total_line", "move_home_implied", "move_away_implied", "source"]
MOVE_FLAG = 1.5  # implied points: a move this big since the weekly build is worth a rebuild / a line in the reply


def _get(url: str, timeout: int = 20) -> dict:
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout) as r:
        return json.loads(r.read().decode())


def _team(a: str) -> str:
    return ESPN_FIX.get(a, a)


def _line(v) -> float | None:
    """'+6.5' / '-3' / 'PK' / 'EVEN' / 6.5 -> float (home team's spread as books quote it)."""
    if v is None:
        return None
    if isinstance(v, (int, float)):
        return float(v)
    s = str(v).strip().lower()
    if s in ("pk", "pick", "even", "ev"):
        return 0.0
    s = re.sub(r"^[ou]", "", s)
    try:
        return float(s)
    except ValueError:
        return None


def _num(v):
    try:
        return None if v in (None, "") else float(v)
    except (TypeError, ValueError):
        return None


def implied(spread_line, total_line):
    """(home, away) implied points from an nflverse-convention spread (+ = home favoured) and the total."""
    if spread_line is None or total_line is None:
        return None, None
    return round((total_line + spread_line) / 2, 2), round((total_line - spread_line) / 2, 2)


def parse_event(e: dict) -> dict:
    """One ESPN scoreboard event -> line dict (spread_line in nflverse convention). Values are None when absent."""
    c = e["competitions"][0]
    side = {t["homeAway"]: _team(t["team"]["abbreviation"]) for t in c["competitors"]}
    st = ((c.get("status") or e.get("status") or {}).get("type") or {}).get("name", "")
    odds = [o for o in (c.get("odds") or []) if o]
    odds.sort(key=lambda o: (o.get("provider") or {}).get("priority", 99))
    r = {"game_id": e.get("id"), "home_team": side.get("home"), "away_team": side.get("away"), "status": st,
         "kickoff_utc": e.get("date"), "spread_line": None, "total_line": None, "open_spread_line": None,
         "open_total_line": None, "details": None, "provider": None, "note": ""}
    if not odds:
        return r
    o = odds[0]
    r["provider"] = (o.get("provider") or {}).get("displayName") or (o.get("provider") or {}).get("name")
    r["details"] = o.get("details")
    ps = o.get("pointSpread") or {}
    home_close = _line(((ps.get("home") or {}).get("close") or {}).get("line"))
    if home_close is None:
        home_close = _line(o.get("spread"))  # ESPN's 'spread' is the home team's quoted line
    home_open = _line(((ps.get("home") or {}).get("open") or {}).get("line"))
    tot = o.get("total") or {}
    total = _num(o.get("overUnder"))
    if total is None:
        total = _line(((tot.get("over") or {}).get("close") or {}).get("line"))
    r["total_line"] = total
    r["open_total_line"] = _line(((tot.get("over") or {}).get("open") or {}).get("line"))
    # cross-check the sign against the text line, e.g. "DET -6.5" (favourite's abbreviation and its line)
    m = re.match(r"\s*([A-Z]{2,3})\s+([-+]?\d+(?:\.\d+)?)", r["details"] or "")
    if home_close is not None and m:
        fav, x = _team(m.group(1)), abs(float(m.group(2)))
        want = -x if fav == side.get("home") else x
        if abs(want - home_close) > 0.01:
            r["note"] = f"spread sign check failed ({r['details']} vs home line {home_close:+g}); spread not used"
            home_close = None
    elif home_close is not None and (r["details"] or "").strip().upper() in ("EVEN", "PK", "PICK"):
        home_close = 0.0
    r["spread_line"] = None if home_close is None else -home_close
    r["open_spread_line"] = None if home_open is None else -home_open
    return r


def _log_path(season: int):
    return DATA / "tracking" / f"lines_log_{season}.csv"


def last_logged(season: int, week: int) -> dict:
    """Last logged line per home team for this week (the line just before kickoff, once ESPN stops showing it)."""
    p = _log_path(season)
    out = {}
    if not p.exists():
        return out
    with open(p) as f:
        for r in csv.DictReader(f):
            if int(r["week"]) == week:
                out[r["home_team"]] = r
    return out


def fetch_week(season: int, week: int, schedule=None, now: dt.datetime | None = None, log: bool = True) -> list[dict]:
    """One dict per game this week (FIELDS). Writes the snapshot and appends changed lines to the move log."""
    import polars as pl

    from . import data
    now = now or dt.datetime.now(ET)
    stamp = now.strftime("%Y-%m-%d %H:%M ET")
    sch = schedule if schedule is not None else data.schedules([season])
    wk = sch.filter(pl.col("week") == week, pl.col("game_type") == "REG").to_dicts()
    live, err = {}, None
    try:
        for e in _get(URL.format(week=week, season=season)).get("events", []):
            p = parse_event(e)
            live[p["home_team"]] = p
    except Exception as e:  # noqa: BLE001 - report, never guess
        err = str(e)[:80]
    prev = last_logged(season, week)
    rows, moves = [], []
    for g in wk:
        home, away = g["home_team"], g["away_team"]
        p = live.get(home) or {}
        kick = f"{g['gameday']} {g['gametime'] or ''}".strip()
        r = {"week": week, "game_id": g.get("espn") or p.get("game_id"), "home_team": home, "away_team": away,
             "kickoff": kick, "status": p.get("status", ""), "spread_line": None, "total_line": None,
             "open_spread_line": p.get("open_spread_line"), "open_total_line": p.get("open_total_line"),
             "details": p.get("details"), "home_implied": None, "away_implied": None, "source": "", "fetched": stamp,
             "note": p.get("note", "")}
        if p and p.get("away_team") and p["away_team"] != away:
            r["note"] = (r["note"] + "; " if r["note"] else "") + f"ESPN lists {p['away_team']} @ {home}: not used"
            p = {}
        sp, to = p.get("spread_line"), p.get("total_line")
        src = f"ESPN/{p['provider']}" if p.get("provider") and (sp is not None or to is not None) else ""
        if sp is None and to is None:
            lg = prev.get(home)
            if lg is not None and lg["spread_line"] != "":
                sp, to = _num(lg["spread_line"]), _num(lg["total_line"])
                src = f"last logged pre-game line ({lg['source']}, {lg['fetched']})"
            else:
                sp, to = g.get("spread_line"), g.get("total_line")
                src = "nflverse schedule"
                why = err and f"ESPN unreachable: {err}" or (f"ESPN shows no line ({p.get('status') or 'game not found'})")
                r["note"] = (r["note"] + "; " if r["note"] else "") + why
        else:
            if sp is None:
                sp = g.get("spread_line")
                r["note"] = (r["note"] + "; " if r["note"] else "") + "no ESPN spread: nflverse spread used"
            if to is None:
                to = g.get("total_line")
                r["note"] = (r["note"] + "; " if r["note"] else "") + "no ESPN total: nflverse total used"
        r["spread_line"], r["total_line"], r["source"] = sp, to, src
        r["home_implied"], r["away_implied"] = implied(sp, to)
        rows.append(r)
        if log and src.startswith("ESPN/"):
            lg = prev.get(home)
            ps, pt = (_num(lg["spread_line"]), _num(lg["total_line"])) if lg else (None, None)
            if lg is None or ps != sp or pt != to:
                ph, pa = implied(ps, pt) if lg else (None, None)
                moves.append({"fetched": stamp, "week": week, "home_team": home, "away_team": away, "kickoff": kick,
                              "spread_line": sp, "total_line": to, "home_implied": r["home_implied"],
                              "away_implied": r["away_implied"], "prev_spread_line": ps, "prev_total_line": pt,
                              "move_home_implied": None if ph is None or r["home_implied"] is None else round(r["home_implied"] - ph, 2),
                              "move_away_implied": None if pa is None or r["away_implied"] is None else round(r["away_implied"] - pa, 2),
                              "source": src})
    out = DATA / "input" / f"lines_{season}_wk{week}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    if moves:
        p = _log_path(season)
        p.parent.mkdir(parents=True, exist_ok=True)
        new = not p.exists()
        with open(p, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=LOG_FIELDS)
            if new:
                w.writeheader()
            w.writerows(moves)
    return rows


def load_snapshot(season: int, week: int) -> list[dict] | None:
    p = DATA / "input" / f"lines_{season}_wk{week}.csv"
    if not p.exists():
        return None
    with open(p) as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in ("spread_line", "total_line", "open_spread_line", "open_total_line", "home_implied", "away_implied"):
            r[k] = _num(r[k])
    return rows


def apply(schedule, rows: list[dict], week: int):
    """Schedule with this week's spread_line / total_line replaced by the fetched lines (other weeks untouched)."""
    import polars as pl
    if not rows:
        return schedule
    upd = pl.DataFrame({"home_team": [r["home_team"] for r in rows],
                        "_sp": [r["spread_line"] for r in rows], "_to": [r["total_line"] for r in rows]},
                       schema={"home_team": pl.Utf8, "_sp": pl.Float64, "_to": pl.Float64})
    wk = pl.col("week") == week
    return (schedule.join(upd, on="home_team", how="left")
            .with_columns(pl.when(wk & pl.col("_sp").is_not_null()).then(pl.col("_sp")).otherwise(pl.col("spread_line")).alias("spread_line"),
                          pl.when(wk & pl.col("_to").is_not_null()).then(pl.col("_to")).otherwise(pl.col("total_line")).alias("total_line"))
            .drop("_sp", "_to"))


def by_team(rows: list[dict]) -> dict:
    out = {}
    for r in rows:
        out[r["home_team"]] = r
        out[r["away_team"]] = r
    return out


def team_view(r: dict | None, team: str) -> dict:
    """The line from one team's side: its spread as books quote it (- = favoured), implied points now and at open."""
    if r is None:
        return {}
    home = team == r["home_team"]
    sp, osp = r["spread_line"], r.get("open_spread_line")
    q = None if sp is None else (-sp if home else sp)
    imp = r["home_implied"] if home else r["away_implied"]
    oh, oa = implied(osp, r.get("open_total_line"))
    oimp = oh if home else oa
    return {"quote": q, "total": r["total_line"], "implied": imp, "open_implied": oimp,
            "move_since_open": None if imp is None or oimp is None else round(imp - oimp, 2)}


def label(r: dict | None, team: str) -> str:
    """Short text for a rankings cell: 'DET -6.5, O/U 54.5 (open -3.5, 47.5) [ESPN/DraftKings, 2026-12-06 12:28 ET]'."""
    if r is None:
        return "no line"
    v = team_view(r, team)
    if v["quote"] is None and v["total"] is None:
        return f"no line [{r['source']}]"
    q = "n/a" if v["quote"] is None else ("PK" if v["quote"] == 0 else f"{v['quote']:+g}")
    s = f"{team} {q}, O/U {v['total'] if v['total'] is not None else 'n/a'}"
    home = team == r["home_team"]
    osp = r.get("open_spread_line")
    if osp is not None or r.get("open_total_line") is not None:
        oq = None if osp is None else (-osp if home else osp)
        s += f" (open {'n/a' if oq is None else ('PK' if oq == 0 else f'{oq:+g}')}, {r.get('open_total_line') or 'n/a'})"
    s += f" [{r['source']}, {r['fetched']}]"
    return s + (f" ({r['note']})" if r.get("note") else "")

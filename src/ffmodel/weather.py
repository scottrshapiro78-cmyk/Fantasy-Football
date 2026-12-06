"""Game-day weather for outdoor games, and its effect on weekly projections (Dec 6 2026, Scott: "add weather checks").

Sources, in order (each row says which one it used and when it was fetched; nothing is filled in by guess):
  1. Manual entries in data/input/weather_manual_<season>.csv (a web check quoted with its source and time).
     Columns: week, home_team, wind_mph, gust_mph, precip_chance, temp_f, condition, source, as_of. Blank = not given.
  2. Open-Meteo hourly forecast at the stadium for the kickoff hour: sustained wind, gusts, precipitation chance, temp.
     (api.open-meteo.com; blocked in some cloud environments, in which case the row says so.)
  3. ESPN game summary / scoreboard (AccuWeather): condition text, temperature, gusts, precipitation chance.
     ESPN gives no sustained wind.
Indoor = nflverse roof "dome"/"closed" or ESPN venue indoor. Indoor games get no adjustment.

Effect sizes (scripts/study_weather.py, 2006-2025 weeks 5-17, 50,815 player-weeks, observed game weather, effects on
top of the model's own weekly projection including the betting line; a term is kept only if |t| >= 2):
  wind 15+ mph sustained: QB -8.1%, WR -6.7%, TE -6.8%, K -8.9%, RB none
  wind 10-14 mph:         WR -3.6% (others none)
  rain or snow:           QB -5.9%, WR -4.3%, TE -11.8%, K -8.1%, RB none   (x the forecast chance of precipitation)
  cold (<= 25F):          none survived
Leave-one-season-out, the adjustment cuts the weekly miss in weather games by 1-2.4% (QB/WR/TE/K) and overall by
0.0-0.2%: under the rule 5 bar of 2%. Scott chose on Dec 6 2026 to fold it into Wk Proj anyway (WEATHER_IN_PROJ = True,
a rule 5 exception he approved); Weather Adj shows the part of Wk Proj that is weather. Defenses were not studied: no adjustment.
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
WEATHER_IN_PROJ = True  # Scott, Dec 6 2026: fold in despite the gain being under the rule 5 2% bar

# share of the projection, from study_weather.py variant C (2006-2025 full-sample fit)
EFFECT = {
    "QB": {"w10": 0.0, "w15": -0.081, "wet": -0.059},
    "RB": {"w10": 0.0, "w15": 0.0, "wet": 0.0},
    "WR": {"w10": -0.036, "w15": -0.067, "wet": -0.043},
    "TE": {"w10": 0.0, "w15": -0.068, "wet": -0.118},
    "K": {"w10": 0.0, "w15": -0.089, "wet": -0.081},
}
WIND_FLAG = 15  # mph sustained: the level where the backtest shows a clear drop

# Stadium locations (home team -> lat, lon) for the Open-Meteo lookup; a few hundred metres off changes nothing.
STADIUM = {
    "ARI": (33.528, -112.263), "ATL": (33.755, -84.401), "BAL": (39.278, -76.623), "BUF": (42.774, -78.787),
    "CAR": (35.226, -80.853), "CHI": (41.862, -87.617), "CIN": (39.095, -84.516), "CLE": (41.506, -81.700),
    "DAL": (32.748, -97.093), "DEN": (39.744, -105.020), "DET": (42.340, -83.046), "GB": (44.501, -88.062),
    "HOU": (29.685, -95.411), "IND": (39.760, -86.164), "JAX": (30.324, -81.637), "KC": (39.049, -94.484),
    "LV": (36.091, -115.184), "LAC": (33.953, -118.339), "LA": (33.953, -118.339), "MIA": (25.958, -80.239),
    "MIN": (44.974, -93.258), "NE": (42.091, -71.264), "NO": (29.951, -90.081), "NYG": (40.813, -74.074),
    "NYJ": (40.813, -74.074), "PHI": (39.901, -75.168), "PIT": (40.447, -80.016), "SF": (37.403, -121.970),
    "SEA": (47.595, -122.332), "TB": (27.976, -82.503), "TEN": (36.166, -86.771), "WAS": (38.908, -76.864),
}
ESPN_FIX = {"WSH": "WAS", "LAR": "LA", "JAC": "JAX"}
UA = {"User-Agent": "ffmodel/1.0"}


def _get(url: str, timeout: int = 20) -> dict:
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout) as r:
        return json.loads(r.read().decode())


def _num(v):
    try:
        return None if v in (None, "") else float(v)
    except (TypeError, ValueError):
        return None


def _espn(event_id: str) -> dict:
    """ESPN summary weather for one game: temp, gusts, precipitation chance, condition, indoor."""
    d = _get(f"https://site.api.espn.com/apis/site/v2/sports/football/nfl/summary?event={event_id}")
    gi = d.get("gameInfo") or {}
    w = gi.get("weather") or {}
    comp = ((d.get("header") or {}).get("competitions") or [{}])[0]
    return {"temp_f": _num(w.get("temperature")), "gust_mph": _num(w.get("gust")),
            "precip_chance": _num(w.get("precipitation")), "condition_id": w.get("conditionId"),
            "espn_indoor": (gi.get("venue") or {}).get("indoor", comp.get("venue", {}).get("indoor")),
            "link": (w.get("link") or {}).get("href")}


def _espn_conditions(season: int, week: int) -> dict:
    """Condition text ("Rain", "Snow", ...) and indoor flag per home team from the ESPN scoreboard."""
    d = _get(f"https://site.api.espn.com/apis/site/v2/sports/football/nfl/scoreboard?seasontype=2&week={week}&dates={season}")
    out = {}
    for e in d.get("events", []):
        c = e["competitions"][0]
        home = next(t for t in c["competitors"] if t["homeAway"] == "home")["team"]["abbreviation"]
        w = e.get("weather") or {}
        out[ESPN_FIX.get(home, home)] = {"condition": w.get("displayValue"), "indoor": (c.get("venue") or {}).get("indoor")}
    return out


def _open_meteo(team: str, kickoff: dt.datetime) -> dict:
    lat, lon = STADIUM[team]
    url = ("https://api.open-meteo.com/v1/forecast?latitude=%s&longitude=%s&hourly=temperature_2m,"
           "precipitation_probability,wind_speed_10m,wind_gusts_10m&wind_speed_unit=mph&temperature_unit=fahrenheit"
           "&timezone=America%%2FNew_York&start_date=%s&end_date=%s") % (lat, lon, kickoff.date(), kickoff.date())
    h = _get(url)["hourly"]
    # average of the kickoff hour and the two after it (the game)
    hrs = [kickoff.replace(minute=0) + dt.timedelta(hours=i) for i in range(3)]
    idx = [h["time"].index(x.strftime("%Y-%m-%dT%H:00")) for x in hrs if x.strftime("%Y-%m-%dT%H:00") in h["time"]]
    if not idx:
        return {}
    avg = lambda k: round(sum(h[k][i] for i in idx) / len(idx), 1)
    return {"wind_mph": avg("wind_speed_10m"), "gust_mph": max(h["wind_gusts_10m"][i] for i in idx),
            "precip_chance": max(h["precipitation_probability"][i] for i in idx), "temp_f": avg("temperature_2m")}


def _manual(season: int, week: int) -> dict:
    p = DATA / "input" / f"weather_manual_{season}.csv"
    if not p.exists():
        return {}
    out = {}
    with open(p) as f:
        for r in csv.DictReader(f):
            if int(r["week"]) == week:
                out[r["home_team"].strip().upper()] = r
    return out


def _wet_text(cond: str | None) -> bool:
    return bool(cond) and bool(re.search(r"rain|shower|drizzle|storm|snow|flurr|sleet|ice", cond, re.I))


def fetch_week(season: int, week: int, schedule=None, now: dt.datetime | None = None) -> list[dict]:
    """One dict per game this week. Writes data/input/weather_<season>_wk<week>.csv (snapshot with fetch time)."""
    import polars as pl

    from . import data
    now = now or dt.datetime.now(ET)
    sch = schedule if schedule is not None else data.schedules([season])
    wk = sch.filter(pl.col("week") == week, pl.col("game_type") == "REG").to_dicts()
    errors = {}
    try:
        cond = _espn_conditions(season, week)
    except Exception as e:  # noqa: BLE001 - report, never guess
        cond, errors["espn_scoreboard"] = {}, str(e)[:80]
    manual = _manual(season, week)
    rows = []
    for g in wk:
        home = g["home_team"]
        t = g["gametime"] or "13:00"
        kick = dt.datetime.fromisoformat(f"{g['gameday']} {t}").replace(tzinfo=ET)
        c = cond.get(home, {})
        indoor = g["roof"] in ("dome", "closed") or c.get("indoor") is True
        r = {"week": week, "home_team": home, "away_team": g["away_team"], "kickoff": kick.strftime("%a %b %d %H:%M ET"),
             "roof": g["roof"], "indoor": indoor, "condition": c.get("condition"), "temp_f": None, "wind_mph": None,
             "gust_mph": None, "precip_chance": None, "source": "", "fetched": now.strftime("%Y-%m-%d %H:%M ET"),
             "note": ""}
        srcs = []
        if not indoor:
            try:
                r.update({k: v for k, v in _open_meteo(home, kick).items() if v is not None})
                srcs.append("Open-Meteo")
            except Exception as e:  # noqa: BLE001
                errors["open_meteo"] = str(e)[:80]
            if g.get("espn"):
                try:
                    e = _espn(str(g["espn"]))
                    for k in ("temp_f", "gust_mph", "precip_chance"):
                        if r[k] is None and e[k] is not None:
                            r[k] = e[k]
                    if e.get("espn_indoor") is True:
                        r["indoor"] = True
                    srcs.append("ESPN/AccuWeather")
                except Exception as e:  # noqa: BLE001
                    errors["espn_summary"] = str(e)[:80]
        m = manual.get(home)
        if m:
            for k in ("wind_mph", "gust_mph", "precip_chance", "temp_f"):
                if _num(m.get(k)) is not None:
                    r[k] = _num(m[k])
            if m.get("condition"):
                r["condition"] = m["condition"]
            srcs.insert(0, f"{m.get('source', 'manual')} ({m.get('as_of', 'no time given')})")
        r["source"] = "; ".join(srcs) if srcs else ("indoor" if r["indoor"] else "NONE")
        if r["indoor"]:
            r["note"] = "indoor"
        elif r["wind_mph"] is None:
            g_ = r["gust_mph"]
            if g_ is not None and g_ < WIND_FLAG:
                r["note"] = f"sustained wind not given, under {WIND_FLAG} mph (gusts {g_:.0f})"
            else:
                r["note"] = ("sustained wind unknown" + (f" (gusts {g_:.0f} mph): get a forecast with sustained wind"
                                                         if g_ is not None else ""))
        if r["precip_chance"] is None and not r["indoor"] and _wet_text(r["condition"]):
            r["note"] = (r["note"] + "; " if r["note"] else "") + "precipitation in forecast text but no chance given"
        rows.append(r)
    if errors:
        for r in rows:
            if not r["indoor"]:
                r["note"] = (r["note"] + "; " if r["note"] else "") + "unreachable: " + ", ".join(errors)
    out = DATA / "input" / f"weather_{season}_wk{week}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["week"])
        w.writeheader()
        w.writerows(rows)
    return rows


def load_snapshot(season: int, week: int) -> list[dict] | None:
    p = DATA / "input" / f"weather_{season}_wk{week}.csv"
    if not p.exists():
        return None
    with open(p) as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["indoor"] = r["indoor"] == "True"
        for k in ("temp_f", "wind_mph", "gust_mph", "precip_chance"):
            r[k] = _num(r[k])
    return rows


def by_team(rows: list[dict]) -> dict:
    out = {}
    for r in rows:
        out[r["home_team"]] = r
        out[r["away_team"]] = r
    return out


def share(pos: str, r: dict | None) -> float | None:
    """Expected change as a share of the projection. 0 indoors / no effect; None if the forecast is missing."""
    if r is None or pos not in EFFECT:
        return 0.0 if r is not None else None
    if r["indoor"]:
        return 0.0
    e = EFFECT[pos]
    s = 0.0
    wind = r["wind_mph"]
    if wind is None and r["gust_mph"] is not None and r["gust_mph"] < 10:
        wind = r["gust_mph"]  # sustained wind is never above the gusts
    if wind is not None:
        s += e["w15"] if wind >= 15 else (e["w10"] if wind >= 10 else 0.0)
    if r["precip_chance"] is not None:
        s += e["wet"] * r["precip_chance"] / 100
    elif _wet_text(r.get("condition")):
        s += e["wet"]
    if wind is None and r["precip_chance"] is None and not _wet_text(r.get("condition")):
        return None
    return s


def label(r: dict | None) -> str:
    """Short text for a rankings cell, with source and fetch time."""
    if r is None:
        return "no forecast"
    if r["indoor"]:
        return "indoor"
    bits = [r.get("condition") or ""]
    if r["temp_f"] is not None:
        bits.append(f"{r['temp_f']:.0f}F")
    if r["wind_mph"] is not None:
        bits.append(f"wind {r['wind_mph']:.0f} mph")
    if r["gust_mph"] is not None:
        bits.append(f"gusts {r['gust_mph']:.0f}")
    if r["precip_chance"] is not None:
        bits.append(f"precip {r['precip_chance']:.0f}%")
    s = ", ".join(b for b in bits if b)
    flag = "BAD WEATHER: " if is_bad(r) else ""
    return f"{flag}{s} [{r['source']}, {r['fetched']}]" + (f" ({r['note']})" if r["note"] else "")


def is_bad(r: dict | None) -> bool:
    if r is None or r["indoor"]:
        return False
    # wind 15+ sustained (or gusts 15+ with sustained wind unknown), precipitation 50%+, or 25F and colder
    wind_risk = (r["wind_mph"] or 0) >= WIND_FLAG or (r["wind_mph"] is None and (r["gust_mph"] or 0) >= WIND_FLAG)
    return (wind_risk or (r["precip_chance"] or 0) >= 50 or (r["temp_f"] is not None and r["temp_f"] <= 25))

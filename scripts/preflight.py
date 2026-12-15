"""Rule 15: pre-decision preflight. Run BEFORE any start/sit, waiver, stash, trade or streaming answer.
Exit 1 = a blocker: say it in the reply (or ask Scott) instead of answering as if the data were current.

  PYTHONPATH=src python3 scripts/check_rules.py preflight <league> "Player A,Player B" [--week N] [--today YYYY-MM-DD]
  league: cbs | burbs.  Players: everyone the answer will name (candidates, the starters they would replace).

What it prints (docs/decision_workflow.md, step 0):
  1. This week's slate from the nflverse schedule (the week label in a file or paste is NOT trusted).
  2. Every source: newest file, its date, age (flag > 2 days), and whether its opponents match this week's games.
     Also flags uploads in /mnt/project-files/uploads/hearth newer than the newest saved expert file (unfiled uploads),
     and whether the model's weekly file has the FantasyPros consensus blended in (Consensus column filled).
  3. Roster file date for the league (a paste from Scott today always overrides it).
  4. Per player: team, opponent, kickoff, already played?, bye week, model status, teammates on Scott's roster
     (stacking), and who is ahead of him on his team at his position (injury contingency).
  4b. LINEUP: his team's lead RB / top 2 WRs / top TE / starting OL and LT on this week's report (ffmodel.lineup, NFL
     report via nflverse + Sleeper, fetched live) and the tested effect on him (QBs: none beyond the betting line).
  5. Game-day weather for each player's game (ffmodel.weather, fetched live: conditions, temperature, wind / gusts,
     chance of precipitation, with source and fetch time) and the tested Weather Adj in points. Bad weather goes in the
     reply with its source; gusts 15+ with no sustained-wind figure is a warning to check a forecast by hand.
  6. Betting line for each player's game (ffmodel.lines, live from ESPN's scoreboard: spread, over/under, opening line,
     source and fetch time), and how far his team's implied total has moved since the model's weekly file was built.
     A move of 1.5+ implied points means the file's Vegas Adj is stale: rebuild or say so in the reply.
It cannot read the web beyond those feeds: the live injury / game-status check (step 0.4) is still done by hand.
"""
import datetime as dt
import re
import sys
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from ffmodel import data, lineup, lines, state, weather
from ffmodel.config import DATA
from ffmodel.schedule_check import current_week, week_games

SEASON = 2026
PF = Path("/mnt/project-files/ff-model")
UPLOADS = Path("/mnt/project-files/uploads/hearth")
EXPERT_DIRS = [DATA / "input" / "expert", PF / "inputs" / "expert"]
OUT_DIRS = [DATA / "output", PF]
INPUT_DIRS = [DATA / "input", PF, PF / "inputs"]
SOURCES = {  # source -> filename prefixes of its weekly files
    # fantasypros_ecr_ppr_: the Friday consensus saved from the dynastyprocess copy (build_weekly writes it, Dec 6 2026)
    "FantasyPros": ("fantasypros_weekly_", "fantasypros_ecr_ppr_"), "Yahoo": ("yahoo_weekly_",),
    "Footballguys": ("fbg_weekly_",), "RotoBaller": ("rotoballer_weekly_",),
    # Sleeper (Dec 14 2026): free api.sleeper.app projections, pulled by build_weekly and refreshed here; shown, NOT in Wk Proj
    "Sleeper": ("sleeper_weekly_",),
}
MAX_AGE = 2  # days (project instruction 4)
ET = ZoneInfo("America/New_York")
TEAM_FIX = {"JAC": "JAX", "LA": "LA", "LAR": "LA", "WSH": "WAS", "ARZ": "ARI"}


def _norm(s):
    return re.sub(r"[^a-z]", "", re.sub(r"\b(jr|sr|ii|iii|iv|v)\b\.?", "", str(s).lower()))


def _wk(f):
    m = re.search(r"wk(\d+)", f.name)
    return int(m.group(1)) if m else -1


def _mtime(f):
    """When the file was last saved. Repo files use their last commit time (a fresh clone resets the file clock)."""
    import subprocess
    root = Path(__file__).resolve().parents[1]
    if root in Path(f).resolve().parents:
        r = subprocess.run(["git", "log", "-1", "--format=%ct", "--", str(f)], cwd=root, capture_output=True, text=True)
        if r.stdout.strip():
            return dt.datetime.fromtimestamp(int(r.stdout.strip()), ET)
    return dt.datetime.fromtimestamp(f.stat().st_mtime, ET)


def newest(dirs, pattern):
    fs = [f for d in dirs if d.exists() for f in d.glob(pattern) if "superseded" not in str(f)]
    return max(fs, key=lambda f: (_wk(f), _mtime(f))) if fs else None


def _team(t):
    t = str(t).strip().upper()
    return TEAM_FIX.get(t, t)


def slate_match(f, games):
    """Share of rows whose (team, opponent) is a game this week. None = the file has no opponent column."""
    try:
        d = pd.read_csv(f)
    except Exception:
        return None
    tcol = next((c for c in d.columns if c.lower() in ("team", "nfl")), None)
    ocol = next((c for c in d.columns if c.lower() in ("matchup", "opp", "opponent")), None)
    if tcol is None or ocol is None:
        return None
    if d[tcol].astype(str).str.len().median() > 4:  # full team names ("Philadelphia Eagles"), not abbreviations
        return None
    ok = n = 0
    for t, o in zip(d[tcol], d[ocol]):
        o = re.sub(r"^(@|v|vs\.?)\s*", "", str(o).strip(), flags=re.I)
        if not o or o in ("nan", "-", "BYE"):
            continue
        n += 1
        ok += games.get(_team(t), {}).get("opp") == _team(o)
    return ok / n if n else None


def byes(sched):
    reg = sched[sched.game_type == "REG"]
    weeks = sorted(reg.week.unique())
    out = {}
    for t in set(reg.home_team) | set(reg.away_team):
        played = set(reg[(reg.home_team == t) | (reg.away_team == t)].week)
        miss = [w for w in weeks if w not in played]
        out[t] = miss[0] if miss else None
    return out


def kickoff(sched, team, week):
    r = sched[(sched.week == week) & (sched.game_type == "REG") & ((sched.home_team == team) | (sched.away_team == team))]
    if r.empty:
        return None
    r = r.iloc[0]
    t = str(r.gametime) if str(r.gametime) not in ("nan", "None") else "13:00"
    return dt.datetime.fromisoformat(f"{r.gameday} {t}").replace(tzinfo=ET)


def run(league, names, week=None, today=None):
    now = dt.datetime.now(ET) if today is None else dt.datetime.combine(today, dt.time(12), ET)
    sched = data.schedules([SEASON]).to_pandas()
    week = week or current_week(sched, now.date())
    games = week_games(sched, week)
    bye = byes(sched)
    block, warn, say = [], [], []

    print("== Already done (STATE.md / run_log.csv: reuse these, don't rerun) ==")
    for line in state.brief(week):
        print("  " + line)
    print()
    print(f"== Week {week} slate (nflverse schedule; ignore week labels in files and pastes) ==")
    print("  " + ", ".join(sorted(f"{t}-{g['opp']}" for t, g in games.items() if g["home"])))
    on_bye = sorted(t for t in bye if t not in games)
    print(f"  on bye: {', '.join(on_bye) or 'none'}")

    sl_note = ""
    try:  # refresh Sleeper's projections (free, allowed host) when this week's file is missing or 6+ hours old
        from ffmodel import sleeper
        slf = PF / "inputs" / "expert" / f"sleeper_weekly_{SEASON}wk{week}.csv"
        if not slf.exists() or (now - _mtime(slf)).total_seconds() > 6 * 3600:
            sleeper.save_week(week, str(PF / "inputs" / "expert"), SEASON)
    except Exception as e:  # noqa: BLE001
        sl_note = f"Sleeper refresh failed ({str(e)[:60]}); using the saved file if any"
        warn.append(sl_note)
    print("\n== Sources ==")
    newest_saved = None
    for src, pres in SOURCES.items():
        cands = [f for d in EXPERT_DIRS if d.exists() for pre in pres for f in d.glob(f"{pre}*.csv") if "superseded" not in str(f)]
        top = max((_wk(f) for f in cands), default=None)
        cands = [f for f in cands if _wk(f) == top]
        # one source saves several files a week (per position, DST, K): judge the week by its best-matching file
        f = max(cands, key=lambda f: ((slate_match(f, games) if slate_match(f, games) is not None else -1), _mtime(f))) if cands else None
        if f is None:
            warn.append(f"{src}: no weekly file on file")
            hint = (" (FantasyPros: check the model file's Consensus column below; it is pulled from the dynastyprocess copy)"
                    if src == "FantasyPros" else "")
            print(f"  {src:12s} none on file -> ask Scott or say it is missing{hint}")
            continue
        age = (now.date() - _mtime(f).date()).days
        m = slate_match(f, games)
        sd = None
        try:
            hd = pd.read_csv(f, nrows=5)
            sd = str(hd["scrape_date"].max()) if "scrape_date" in hd else None
        except Exception:  # noqa: BLE001
            pass
        cover = (f"consensus scraped {sd} (a Friday scrape is for that weekend's games)" if sd
                 else "slate not checkable (no opponent column)") if m is None else (
            f"covers this week ({m:.0%} of opponents match)" if m >= 0.8 else f"DOES NOT cover week {week} ({m:.0%} match)")
        flag = f"  STALE ({age} days)" if age > MAX_AGE else ""
        print(f"  {src:12s} {f.name}  saved {_mtime(f):%a %b %d %H:%M} ET{flag}; {cover}")
        newest_saved = max(newest_saved or _mtime(f), _mtime(f))
        if m is not None and m < 0.8:
            say.append(f"{src}'s newest file ({f.name}) is for another slate, so it is not used for this week")
        if age > MAX_AGE:
            say.append(f"{src} is {age} days old ({_mtime(f):%b %d})")
        if m is None and not sd:
            say.append(f"{src} file has no opponents, so its week can't be verified (saved {_mtime(f):%b %d})")
    ros = newest(EXPERT_DIRS, "*_ros_*.csv")
    if ros is not None:
        print(f"  {'ROS experts':12s} newest {ros.name}  saved {_mtime(ros):%b %d} (rest of season, not this week)")

    if UPLOADS.exists() and newest_saved is not None:
        # an upload recorded in inputs/uploads_index.csv (scripts/state.py file-upload) is already filed
        late = [u for u in state.unfiled_uploads() if _mtime(u) > newest_saved]
        for u in late:
            head = u.open("rb").read(80).split(b"\n")[0].decode("utf-8", "replace")
            warn.append(f"unfiled upload {u.name[:8]} ({_mtime(u):%b %d %H:%M}): {head[:60]}")
        if late:
            print(f"  {len(late)} upload(s) newer than any saved expert file: open them, they may be this week's rankings")

    wf = newest(OUT_DIRS, f"weekly_{SEASON}_wk*_{league}.xlsx")
    model = None
    if wf is None or _wk(wf) != week:
        block.append(f"model weekly file for week {week} ({league}) not found (newest: {wf.name if wf else 'none'})")
    else:
        model = pd.read_excel(wf, sheet_name="Overall")
        age = (now.date() - _mtime(wf).date()).days
        cons = model["Consensus"].notna().mean() if "Consensus" in model else 0
        print(f"  {'Model':12s} {wf.name}  built {_mtime(wf):%a %b %d %H:%M} ET{'  STALE (%d days)' % age if age > MAX_AGE else ''}; "
              f"FantasyPros consensus blended: {'yes' if cons > 0.3 else 'NO'}"
              + (f"; experts blended: {', '.join(c.replace(' (model scale)', '') for c in model.columns if c.endswith('(model scale)') and model[c].notna().any())}"
                 if any(c.endswith("(model scale)") for c in model.columns) else ""))
        if age > MAX_AGE:
            say.append(f"the model's week {week} file was built {_mtime(wf):%b %d}; injury statuses in it are from then")
        if cons <= 0.3:
            say.append("the model file has no FantasyPros consensus blend yet (Friday snapshot loads on the Saturday run)")

    # Roster freshness gate (Dec 15): Scott's roster must be confirmed after the previous NFL week's last game
    try:
        from ffmodel.roster_check import current
        _, rblock, rnotes = current(league, week)
        block.extend(rblock)
        for n in rnotes:
            print("  ROSTER:", n)
    except Exception as e:  # noqa: BLE001
        block.append(f"roster freshness check failed ({str(e)[:80]}); ask Scott for his current {league} roster")
    rf = newest(INPUT_DIRS, f"{league}_rosters_{SEASON}wk*.csv")
    print(f"\n== Rosters ({league}) ==")
    if rf is None:
        block.append(f"no {league} roster file")
    else:
        print(f"  {rf.name} saved {_mtime(rf):%a %b %d} ET. A roster or free-agent list Scott pasted today overrides it.")
        if (now.date() - _mtime(rf).date()).days > MAX_AGE:
            say.append(f"{league} roster file is from {_mtime(rf):%b %d}; use Scott's paste, or ask for his current roster")

    try:
        wx = weather.fetch_week(SEASON, week, data.schedules([SEASON]), now=dt.datetime.now(ET))
    except Exception as e:  # noqa: BLE001
        wx = weather.load_snapshot(SEASON, week)
        warn.append(f"weather: live fetch failed ({str(e)[:60]}); {'using the saved snapshot' if wx else 'no forecast on file'}")
    wxt = weather.by_team(wx or [])
    try:
        ln = lines.fetch_week(SEASON, week, data.schedules([SEASON]), now=dt.datetime.now(ET))
    except Exception as e:  # noqa: BLE001
        ln = lines.load_snapshot(SEASON, week)
        warn.append(f"betting lines: live fetch failed ({str(e)[:60]}); {'using the saved snapshot' if ln else 'no line on file'}")
    lnt = lines.by_team(ln or [])
    try:  # teammates out (ffmodel.lineup): live NFL report + Sleeper, so it is fresher than the weekly file
        lu, lu_src = lineup.team_flags(SEASON, week)
        lu = {r["team"]: r for r in lu.iter_rows(named=True)} if lu.height else {}
        lu_at = dt.datetime.now(ET)
    except Exception as e:  # noqa: BLE001
        lu, lu_src, lu_at = None, "", None
        warn.append(f"teammates-out check failed ({str(e)[:60]}); check the team's injury report (OL included) by hand")

    sl = None
    try:
        slf = PF / "inputs" / "expert" / f"sleeper_weekly_{SEASON}wk{week}.csv"
        if slf.exists():
            sl = pd.read_csv(slf)
            sl["k"] = sl.player.map(_norm)
            sl = sl.sort_values(f"pts_{league}", ascending=False).drop_duplicates("k").set_index("k")
            sl["prk"] = sl.groupby("pos")[f"pts_{league}"].rank(ascending=False, method="min")
    except Exception as e:  # noqa: BLE001
        warn.append(f"Sleeper file unreadable ({str(e)[:60]})")
    print("\n== Players ==")
    mine = model[model["My Team"].notna()] if model is not None and "My Team" in model else pd.DataFrame(columns=["Player", "Team", "Pos"])
    for n in [x.strip() for x in names.split(",") if x.strip()]:
        row = model[model.Player.str.lower() == n.lower()] if model is not None else pd.DataFrame()
        if row.empty:
            row = model[model.Player.str.lower().str.contains(n.lower(), regex=False)] if model is not None else row
        if row.empty:
            block.append(f"{n}: not in the model's week {week} file (check spelling, team, or whether he is on a roster)")
            continue
        r = row.iloc[0]
        t = r.Team
        k = kickoff(sched, t, week)
        played = k is not None and k <= now
        g = games.get(t)
        stack = [p for p in mine[mine.Team == t].Player if p != r.Player]
        rate = "Base PPG" if "Base PPG" in model else "Wk Proj"  # healthy scoring rate, so an injured starter still shows as ahead
        ahead = model[(model.Team == t) & (model.Pos == r.Pos) & (model[rate] > r[rate])]
        qb = model[(model.Team == t) & (model.Pos == "QB")].sort_values("Wk Proj", ascending=False).head(1)
        print(f"  {r.Player} ({r.Pos}, {t}) {'vs ' + g['opp'] if g and g['home'] else ('@ ' + g['opp'] if g else 'BYE')}"
              f", kickoff {k:%a %H:%M} ET{' ALREADY PLAYED/LOCKED' if played else ''}" if k else f"  {r.Player} ({r.Pos}, {t}) BYE")
        print(f"     model {r['Wk Proj']} (status in file: {r.Status if pd.notna(r.Status) else 'none'}); bye week {bye.get(t)}"
              f"; on Scott's roster: {'yes' if r.Player in set(mine.Player) else 'no'}")
        if sl is not None:
            q = sl.loc[_norm(r.Player)] if _norm(r.Player) in sl.index else None
            print(f"     SLEEPER: " + (f"{q[f'pts_{league}']:.1f} pts in {league} scoring ({q.pos}{int(q.prk)}), pulled {q.pulled_utc} UTC; "
                                       "own points, comparable to Footballguys/Yahoo points, not to Wk Proj; NOT in Wk Proj"
                                       if q is not None else "no projection for him"))
        if stack:
            print(f"     STACK: Scott also has {len(stack)} {t} player(s): {', '.join(stack)}")
        if not ahead.empty:
            print("     ahead of him at " + r.Pos + ": " + ", ".join(f"{a.Player} {a[rate]} PPG ({a.Status if pd.notna(a.Status) else 'healthy'})"
                                                      for _, a in ahead.head(3).iterrows()))
        if not qb.empty and r.Pos != "QB":
            q = qb.iloc[0]
            print(f"     QB: {q.Player} ({q.Status if pd.notna(q.Status) else 'no tag in file'})")
        if lu is not None and g and not played:
            lr = lu.get(t, {})
            sh = lineup.share(r.Pos, lr, lineup._norm(r.Player)) if r.Pos in lineup.EFFECT else 0.0
            eff = (f"tested effect on him {100 * sh:+.1f}% = {sh * r['Wk Proj']:+.1f} pts ({'in' if lineup.LINEUP_IN_PROJ else 'NOT in'} Wk Proj)"
                   if sh else ("no measurable effect on a QB beyond the betting line (2006-2025)" if r.Pos == "QB"
                               else "no tested effect on him"))
            txt = lr.get("lineup_out") or "no starter listed"
            print(f"     LINEUP ({t}, {lu_src}, {lu_at:%a %H:%M} ET): {txt}; {eff}")
            if lr.get("rb1") or lr.get("wr1") or lr.get("wr2") or lr.get("te1") or lr.get("lt") or (lr.get("ol_out") or 0) >= 1:
                say.append(f"{r.Player}: {t} starters out: {txt}; {eff}")
        if g and not played:
            w = wxt.get(t)
            sh = weather.share(r.Pos, w)
            pts = r["Weather Adj"] if "Weather Adj" in r and pd.notna(r["Weather Adj"]) else (sh * r["Wk Proj"] if sh is not None else None)
            adj = "" if sh is None or pts is None else f"; Weather Adj {pts:+.1f} pts ({100 * sh:+.0f}%)"
            print(f"     WEATHER: {weather.label(w)}{adj}")
            if w is None:
                warn.append(f"{r.Player}: no weather forecast for his game; check one by hand before answering")
            elif weather.is_bad(w):
                say.append(f"{r.Player}: {weather.label(w)}{adj} ({'already in' if weather.WEATHER_IN_PROJ else 'not in'} the model's Wk Proj; file weather fetched at build time)")
            if w is not None and not w["indoor"] and w["wind_mph"] is None and (w["gust_mph"] or 0) >= weather.WIND_FLAG:
                warn.append(f"{r.Player}: gusts {w['gust_mph']:.0f} mph but no sustained-wind forecast; check one "
                            "(web) and add it to data/input/weather_manual_2026.csv with source and time")
        if g:
            lr = lnt.get(t)
            v = lines.team_view(lr, t)
            print(f"     LINE: {lines.label(lr, t)}")
            if lr is None or v.get("implied") is None:
                warn.append(f"{r.Player}: no betting line for his game; check one by hand (ESPN / a sportsbook) before answering")
            elif lr["source"] == "nflverse schedule" and not played:
                warn.append(f"{r.Player}: live line unavailable ({lr['note']}); using the nflverse schedule line")
            fi = r.get("Team Implied Pts")  # for a defense: the opponent's implied points
            if r.Pos == "DEF":
                v = lines.team_view(lr, g["opp"])
            if not played and v.get("implied") is not None and fi is not None and pd.notna(fi):
                mv = v["implied"] - float(fi)
                print(f"     implied {v['implied']:.1f} now vs {float(fi):.1f} in the model file ({mv:+.1f})")
                if abs(mv) >= lines.MOVE_FLAG:
                    say.append(f"{r.Player}: {t}'s implied total moved {mv:+.1f} since the model file was built "
                               f"({float(fi):.1f} -> {v['implied']:.1f}, {lr['source']} {lr['fetched']}); its Vegas Adj is stale, "
                               "rebuild the weekly file (scripts/build_weekly.py) before quoting Wk Proj")
        if played:
            warn.append(f"{r.Player}'s game has kicked off: he can't be started, benched or added for this week")

    print("\n== Still to do by hand (decision_workflow.md step 0) ==")
    print("  - Web check NOW: official game status (Out / Doubtful / Questionable) and news for every player above, their QB "
          "and the starter ahead of them. Quote the source and its time.")
    print("  - Weather: quote the WEATHER line (source + fetch time) for any outdoor game in the answer; if the wind is "
          "unknown or the forecast is more than 12 hours old, check a current forecast on the web.")
    print("  - Lines: quote the LINE (spread, total, source + fetch time) in the per-source table; if SAY IN REPLY shows a "
          "line move of 1.5+ implied points, run scripts/refresh_lines.py --rebuild before quoting Wk Proj.")
    print("  - Use Scott's pasted roster / free-agent list as the truth for his league; pick only from his free-agent list.")
    print("  - Compare numbers only on the same scale (see the source table rule); show the per-source table.")
    for w in warn:
        print("WARNING:", w)
    for s in say:
        print("SAY IN REPLY:", s)
    for b in block:
        print("BLOCKER:", b)
    print("preflight ok" if not block else f"{len(block)} blocker(s): fix or tell Scott before answering")
    return 1 if block else 0


def main(argv):
    def opt(name):
        if name in argv:
            i = argv.index(name); v = argv[i + 1]; del argv[i:i + 2]; return v
        return None
    wk = opt("--week"); td = opt("--today")
    league, names = argv[0], argv[1] if len(argv) > 1 else ""
    return run(league, names, int(wk) if wk else None, dt.date.fromisoformat(td) if td else None)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

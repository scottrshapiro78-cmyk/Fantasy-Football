"""Game-day line check: fetch the live betting lines and show what moved since the model's weekly file was built.

PYTHONPATH=src python3 scripts/refresh_lines.py [week] [--rebuild]

Fetches this week's spread and over/under for every game from ESPN's scoreboard (ffmodel.lines: source and fetch time
on every row, line changes appended to data/tracking/lines_log_<season>.csv), then compares each team's implied total
with the Team Implied Pts in data/output/weekly_<season>_wk<week>_burbs.xlsx. Moves of 1.5+ implied points are flagged
(LINE MOVE), with Scott's teams first. --rebuild reruns scripts/build_weekly.py when anything moved that far, so Vegas Adj
and Wk Proj use the new lines. Games that have kicked off are listed but not flagged.
Exit 0 always (a fetch failure is printed, never filled in).
"""
import datetime as dt
import subprocess
import sys
from pathlib import Path

import pandas as pd

from ffmodel import data, lines
from ffmodel.config import DATA
from ffmodel.schedule_check import current_week

SEASON = 2026
ROOT = Path(__file__).resolve().parent.parent


def main(argv):
    rebuild = "--rebuild" in argv
    argv = [a for a in argv if a != "--rebuild"]
    sch = data.schedules([SEASON])
    now = dt.datetime.now(lines.ET)
    week = int(argv[0]) if argv else current_week(sch.to_pandas(), now.date())
    rows = lines.fetch_week(SEASON, week, sch, now=now)
    live = sum(r["source"].startswith("ESPN/") for r in rows)
    print(f"LINES week {week}: {live}/{len(rows)} games live from ESPN, fetched {now:%a %b %d %H:%M} ET")
    wf = DATA / "output" / f"weekly_{SEASON}_wk{week}_burbs.xlsx"
    built, mine = {}, set()
    if wf.exists():
        m = pd.read_excel(wf, sheet_name="Overall")
        nd = m[m.Pos != "DEF"].dropna(subset=["Team Implied Pts"])
        built = nd.groupby("Team")["Team Implied Pts"].first().to_dict()
        if "My Team" in m:
            mine = set(m[m["My Team"].notna()].Team)
        print(f"  compared with {wf.name} (built {dt.datetime.fromtimestamp(wf.stat().st_mtime, lines.ET):%a %b %d %H:%M} ET)")
    else:
        print(f"  no weekly file for week {week} in data/output: moves since the build can't be shown")
    flagged = []
    for r in sorted(rows, key=lambda r: r["kickoff"]):
        started = r["status"] not in ("", "STATUS_SCHEDULED")
        for t in (r["away_team"], r["home_team"]):
            v = lines.team_view(r, t)
            b = built.get(t)
            mv = None if b is None or v["implied"] is None else round(v["implied"] - b, 1)
            tag = ""
            if mv is not None and abs(mv) >= lines.MOVE_FLAG and not started:
                tag = "  LINE MOVE"
                flagged.append((t in mine, t, mv))
            print(f"  {'*' if t in mine else ' '} {t:3s} implied {v['implied'] if v['implied'] is not None else 'n/a':>5}"
                  f"  file {b if b is not None else 'n/a':>5}  move {'' if mv is None else f'{mv:+.1f}':>5}"
                  f"  {lines.label(r, t)}{' (started)' if started else ''}{tag}")
    print("  * = team with a player on Scott's Burbs roster")
    for m_, t, mv in sorted(flagged, reverse=True):
        print(f"LINE MOVE: {t} implied {mv:+.1f} since the weekly build{' (Scott has a player)' if m_ else ''}")
    if flagged and rebuild:
        r = subprocess.run([sys.executable, "scripts/build_weekly.py", str(SEASON), str(week)], cwd=ROOT,
                           capture_output=True, text=True, env={**__import__("os").environ, "PYTHONPATH": str(ROOT / "src")})
        print("REBUILT weekly files with the new lines" if r.returncode == 0 else "REBUILD FAILED: " + r.stderr[-500:])
    elif flagged:
        print("Rerun with --rebuild (or scripts/build_weekly.py) so Vegas Adj and Wk Proj use the new lines.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

"""One-command weekly rebuild (replaces the step-by-step routine).

PYTHONPATH=src python3 scripts/weekly_refresh.py [--copy-to /mnt/project-files/ff-model] [--force]

Refreshes 2026 data, finds the last completed week W, builds features/dst tables, ROS (W) and weekly (W+1),
scorecard (W), expert scorecard (W, Yahoo / Footballguys / RotoBaller / FantasyPros vs the model, appended to
/mnt/project-files/ff-model/expert_scorecard.csv), and prints a short summary plus the DATA CHECK and LINES lines
(build_weekly fetches the live ESPN betting lines; on game day use scripts/refresh_lines.py for a quick line-move check). Does NOT do the web news sweep;
that stays manual and optional.

Reuse (Dec 6 2026, Scott: don't rerun what was already run and saved): after the cheap data download, the inputs are
fingerprinted (nflverse 2026 raw tables, live injury feeds, data/input files, FantasyPros snapshot date, game-day
weather, code version). If they match the last successful refresh and its outputs are still saved, the builds are
skipped and the script prints "SKIP" with the time of the run being reused. --force rebuilds anyway. Every run
(ok, skipped or failed) is appended to /mnt/project-files/ff-model/run_log.csv and STATE.md (ffmodel.state).
"""
import shutil
import subprocess
import sys
from pathlib import Path

import nflreadpy as nfl
import polars as pl

from ffmodel import data, dst, expert, features, ros, state, weather
from ffmodel.config import DATA

ROOT = Path(__file__).resolve().parent.parent
SEASON = 2026


def run(*args):
    r = subprocess.run([sys.executable, *args], cwd=ROOT, capture_output=True, text=True,
                       env={**__import__("os").environ, "PYTHONPATH": str(ROOT / "src"),
                            # the copy happens at the end of this refresh, so builds should not flag NOT COPIED
                            **({"FF_COPY_PENDING": "1"} if "--copy-to" in sys.argv else {})})
    if r.returncode:
        print(r.stdout[-1500:], r.stderr[-1500:])
        state.log("weekly_refresh", status="failed", note=f"{' '.join(args)} failed")
        sys.exit(f"FAILED: {' '.join(args)}")
    return r.stdout


def last_completed_week() -> int:
    s = nfl.load_schedules([SEASON]).filter(pl.col("game_type") == "REG")
    done = s.group_by("week").agg(pl.col("home_score").is_not_null().all().alias("d")).filter("d")
    return int(done["week"].max())


def inputs_fingerprint(w: int) -> tuple[str, str]:
    """Fingerprint of everything the refresh reads. Returns (fingerprint, feed description)."""
    parts = {"week": w, "code": state.code_version()}
    for p in sorted((DATA / "raw").glob(f"*/{SEASON}.parquet")):
        parts[f"raw/{p.parent.name}"] = pl.read_parquet(p)
    for p in sorted((DATA / "input").glob("*")):
        if p.is_file() and not p.name.startswith(f"weather_{SEASON}_wk"):  # build-time snapshot, carries its fetch time
            parts[f"input/{p.name}"] = p
    for p in sorted((state.PF / "inputs" / "expert").glob(f"*_{SEASON}wk{w + 1}*.csv")):  # Scott's pasted expert files feed Wk Proj
        parts[f"expert/{p.name}"] = p
    feed, desc = ros.injury_feed(SEASON)
    parts["injury_feed"] = feed if feed is not None else "none"
    sl = ros.sleeper_injuries()
    parts["sleeper"] = sl if sl is not None else "none"
    try:
        raw = expert._fetch()
        parts["fantasypros_scrape"] = str(raw["scrape_date"].max()) if raw is not None else "none"
    except Exception as e:  # noqa: BLE001
        parts["fantasypros_scrape"] = f"error {e}"
    try:
        wx = weather.fetch_week(SEASON, w + 1, data.schedules([SEASON]))
        # only what moves Wk Proj (the tested weather effect per position), not the fetch time
        parts["weather"] = sorted((t, tuple(round(weather.share(p, r) or 0, 3) for p in weather.EFFECT))
                                  for t, r in weather.by_team(wx).items())
    except Exception:  # noqa: BLE001
        parts["weather"] = "unavailable"
    return state.fingerprint(parts), f"feed: {desc}; sleeper ok: {sl is not None}"


def main():
    force = "--force" in sys.argv
    for f in (data.rosters_weekly, data.opportunity, data.team_weeks, data.injuries, data.snap_counts, data.depth_charts):
        f([SEASON], refresh_current=True)
    fresh_container = not (DATA / "processed" / "player_seasons.parquet").exists()
    if fresh_container:  # the injury feed needs the processed player table
        run("scripts/build_history.py")
    w = last_completed_week()
    fp, feed_desc = inputs_fingerprint(w)
    prev = state.fresh("weekly_refresh", fp)
    if prev and not force:
        print(f"SKIP: inputs unchanged since the {prev['time_et']} ET refresh (fingerprint {fp}); reusing its files: "
              f"{prev['outputs'].replace(';', ', ')}. Use --force to rebuild anyway.")
        print(feed_desc)
        state.log("weekly_refresh", w + 1, status="skipped", fingerprint=fp, note=f"inputs unchanged since {prev['time_et']}")
        return
    if not fresh_container:
        run("scripts/build_history.py")
    out = DATA / "processed"
    features.build().write_parquet(out / "features.parquet")
    dst.team_seasons().write_parquet(out / "dst_seasons.parquet")
    (DATA / "output").mkdir(parents=True, exist_ok=True)
    print(feed_desc)
    logs = [run("scripts/build_ros.py", str(SEASON), str(w), "--refit"),
            run("scripts/build_weekly.py", str(SEASON), str(w + 1)),
            run("scripts/scorecard.py", str(SEASON), str(w))]
    print(f"last completed week {w}; built ROS (through {w}), weekly {w + 1}, scorecard {w}")
    # Expert scorecard: reads Scott's pasted weekly files in /mnt/project-files/ff-model/inputs/expert (never committed).
    # Non-fatal: a missing mount or file must not block the refresh.
    ex = subprocess.run([sys.executable, "scripts/expert_scorecard.py", str(w)], cwd=ROOT, capture_output=True, text=True,
                        env={**__import__("os").environ, "PYTHONPATH": str(ROOT / "src"),
                            # the copy happens at the end of this refresh, so builds should not flag NOT COPIED
                            **({"FF_COPY_PENDING": "1"} if "--copy-to" in sys.argv else {})})
    print(f"EXPERT SCORECARD wk{w}: " + ("written to expert_scorecard.csv" if ex.returncode == 0
                                         else "FAILED - " + ex.stderr.strip()[-300:]))
    for l in logs:
        for line in l.splitlines():
            if line.startswith(("DATA CHECK", "LINES")):
                print(line)
    chk = subprocess.run([sys.executable, "scripts/check_rules.py", str(w + 1)], cwd=ROOT, capture_output=True, text=True,
                         env={**__import__("os").environ, "PYTHONPATH": str(ROOT / "src"),
                            # the copy happens at the end of this refresh, so builds should not flag NOT COPIED
                            **({"FF_COPY_PENDING": "1"} if "--copy-to" in sys.argv else {})})
    print(chk.stdout.strip())
    rules_ok = chk.returncode == 0
    if not rules_ok:
        print(chk.stderr.strip()[-2000:])
    print("RULES CHECK: " + ("passed" if rules_ok else "FAILED (see above) - report this at the top of the post"))
    outs = sorted(p.name for p in (DATA / "output").glob(f"*_wk{w + 1}_*.xlsx"))
    if "--copy-to" in sys.argv:
        dest = Path(sys.argv[sys.argv.index("--copy-to") + 1])
        for p in (DATA / "output").glob(f"*_wk{w + 1}_*.xlsx"):
            shutil.copy(p, dest)
        for p in (DATA / "output").glob("accuracy_2026_*.xlsx"):
            shutil.copy(p, dest)
        print("copied to", dest)
        synced = state.sync_docs()
        if synced:
            print("docs synced to the project folder:", ", ".join(synced))
    state.log("weekly_refresh", w + 1, status="ok" if rules_ok else "failed", outputs=outs, fingerprint=fp,
              note=f"ROS thru {w}, weekly {w + 1}, scorecard {w}; {feed_desc}" + ("" if rules_ok else "; RULES CHECK FAILED"))
    if not rules_ok:
        sys.exit(1)


main()

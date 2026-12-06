"""Read and update the shared run state (STATE.md + run_log.csv in /mnt/project-files/ff-model). See ffmodel/state.py.

  PYTHONPATH=src python3 scripts/state.py show [week]          # short state: what is built, filed, unfiled
  PYTHONPATH=src python3 scripts/state.py render               # rewrite the AUTO block of STATE.md
  PYTHONPATH=src python3 scripts/state.py log <task> [--week N] [--league L] [--status ok|failed|skipped]
                                              [--out file1,file2] [--note "..."]
  PYTHONPATH=src python3 scripts/state.py file-upload <upload id or prefix> <saved file | "ignored: reason"> [note]
  PYTHONPATH=src python3 scripts/state.py sync-docs           # copy docs/*.md (master) to the project folder

Log every run that saves something another session could reuse: builds, scorecards, playoff sims, trade searches,
pasted files saved to inputs/expert, studies, answers banked in answers.md. Task names in use:
weekly_refresh, build_weekly, build_ros, inactives_check, playoff_sim, trade_finder, league_week, expert_scorecard,
expert_file (a paste/upload saved), fantasypros_snapshot, study, answer, docs.
"""
import sys

from ffmodel import state


def opt(argv, name, default=""):
    if name in argv:
        i = argv.index(name)
        v = argv[i + 1]
        del argv[i:i + 2]
        return v
    return default


def main(argv):
    if not argv or argv[0] == "show":
        wk = int(argv[1]) if len(argv) > 1 else None
        print("\n".join(state.brief(wk)))
        return 0
    cmd, rest = argv[0], argv[1:]
    if cmd == "render":
        print(state.render() or "project folder not mounted: nothing rendered")
    elif cmd == "log":
        week, league = opt(rest, "--week") or None, opt(rest, "--league")
        status, out, note = opt(rest, "--status", "ok"), opt(rest, "--out"), opt(rest, "--note")
        r = state.log(rest[0], week, league, status, [o for o in out.split(",") if o], note=note)
        print("logged:", r["time_et"], r["task"], r["week"], r["status"])
    elif cmd == "file-upload":
        state.file_upload(rest[0], rest[1], rest[2] if len(rest) > 2 else "")
        state.render()
        print("filed", rest[0], "->", rest[1])
    elif cmd == "sync-docs":
        print("synced:", ", ".join(state.sync_docs()) or "nothing to copy")
    else:
        print(__doc__)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

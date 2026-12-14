"""Save Sleeper's weekly projections (free; scored for Burbs and CBS) to the project folder's inputs/expert.
PYTHONPATH=src python3 scripts/fetch_sleeper.py <week> [week ...]
build_weekly.py and preflight do this on their own; use this for a one-off pull. Sleeper rewrites past weeks after the
games, so only a pull made before kickoff is a clean pre-game projection (the file's pulled_utc column says when)."""
import sys

from ffmodel import sleeper

for w in sys.argv[1:]:
    print(sleeper.save_week(int(w), "/mnt/project-files/ff-model/inputs/expert"))

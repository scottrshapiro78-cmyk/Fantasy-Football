"""Game weather text (and temp / wind) for every game from nflverse play-by-play, for scripts/study_weather.py.

FF_DATA=data_2006 PYTHONPATH=src python3 scripts/fetch_pbp_weather.py [first=2006] [last=2025]
Writes <DATA>/raw/pbp_weather.parquet (one row per game). Takes a few minutes (downloads a season of play-by-play at a time).
"""
import sys

import nflreadpy as nfl
import polars as pl

from ffmodel.config import DATA

first = int(sys.argv[1]) if len(sys.argv) > 1 else 2006
last = int(sys.argv[2]) if len(sys.argv) > 2 else 2025
out = []
for s in range(first, last + 1):
    out.append(nfl.load_pbp([s]).select("game_id", "season", "week", "weather", "temp", "wind", "roof").unique("game_id"))
    print(s, out[-1].height, flush=True)
(DATA / "raw").mkdir(parents=True, exist_ok=True)
pl.concat(out, how="diagonal_relaxed").write_parquet(DATA / "raw" / "pbp_weather.parquet")

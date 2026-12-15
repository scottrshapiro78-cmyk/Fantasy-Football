"""Roster freshness gate (Scott, Dec 15 2026).

The flaw it fixes: on Dec 15 (NFL week 15) a session named Chris Rodriguez Jr. as "the natural drop" in CBS from the
Dec 12 (week 14) roster. Scott had already dropped him in both leagues. Rule 15 said "ask for a fresh roster when the
saved one is not from this week", but nothing enforced it: preflight only printed a note after 2+ days, and the
add/drop guard never looked at the roster's date at all.

What this module enforces:
 1. `my_rosters_current_asof.json` (project folder) records when each league's roster was last confirmed by a FULL
    paste from Scott. Editing one player in my_rosters_current.csv does not make the roster fresh; only a full paste
    (or Scott confirming the whole roster) moves the date: `set_asof(league, when, source)`.
 2. A roster is current for NFL week N only if it was confirmed after the last game of week N-1. Otherwise
    `check(league, week)` returns a BLOCKER: no add, drop, lineup or "who is on your team" answer may name a roster
    player before Scott pastes his current roster.
 3. Confirmed rows in decisions/moves_2026.csv dated on or after the as-of date are applied (drops removed, adds added),
    so a move Scott reports is honored even before a full paste.
"""
from __future__ import annotations

import datetime as dt
import json

import pandas as pd
import polars as pl

from ffmodel import data
from ffmodel.state import PF

ROSTER = PF / "my_rosters_current.csv"
ASOF = PF / "my_rosters_current_asof.json"
MOVES = PF / "decisions" / "moves_2026.csv"
SEASON = 2026


def asof(league: str) -> dict:
    return json.loads(ASOF.read_text()).get(league, {}) if ASOF.exists() else {}


def set_asof(league: str, when: str, source: str) -> None:
    """Call only after saving a FULL roster paste (or Scott confirming the whole roster). when: ISO date-time, ET."""
    d = json.loads(ASOF.read_text()) if ASOF.exists() else {}
    d[league] = {"as_of": when, "source": source}
    ASOF.write_text(json.dumps(d, indent=1) + "\n")


def week_start(week: int) -> dt.date:
    """First day of NFL week `week` for roster purposes: the day after the last game of week-1."""
    s = data.schedules([SEASON]).filter((pl.col("game_type") == "REG") & (pl.col("week") == week - 1))
    last = max(dt.date.fromisoformat(str(g)) for g in s["gameday"].to_list())
    return last + dt.timedelta(days=1)


def current(league: str, week: int, today: dt.date | None = None) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Scott's roster for `league` with logged moves applied. Returns (roster, blockers, notes)."""
    block, notes = [], []
    r = pd.read_csv(ROSTER)
    r = r[r.league == league].copy()
    a = asof(league)
    if not a:
        block.append(f"{league}: no as-of date for my_rosters_current.csv; ask Scott to paste his current {league} roster")
        when = None
    else:
        when = dt.datetime.fromisoformat(a["as_of"]).date()
        start = week_start(week)
        if when < start:
            block.append(f"{league} roster last confirmed {when:%b %d} ({a.get('source', '')}), before NFL week {week} "
                         f"started ({start:%b %d}). Do not name any roster player as a drop, start or bench: "
                         f"ask Scott to paste his current {league} roster first")
    if MOVES.exists() and when is not None:
        m = pd.read_csv(MOVES)
        m = m[(m.league == league) & (m.status == "confirmed") & (pd.to_datetime(m.date_et).dt.date >= when)]
        for _, row in m.iterrows():
            if row.action == "drop" and row.player in set(r.player):
                r = r[r.player != row.player]
                notes.append(f"{league}: {row.player} dropped ({row.date_et}, moves log) - removed")
            elif row.action == "add" and row.player not in set(r.player):
                r = pd.concat([r, pd.DataFrame([{"league": league, "pos": row.pos, "player": row.player,
                                                  "status": "", "source": f"moves log {row.date_et}"}])])
                notes.append(f"{league}: {row.player} added ({row.date_et}, moves log)")
    return r, block, notes

"""Add/drop guard (Scott, Dec 12 2026, after the CBS Sampson-for-Lemon suggestion he declined).

The flaw it fixes: we ranked the drop by raw projection alone. Lemon was Scott's only backup WR, and Sampson would not
have started, so the move gained no points this week and lost depth for the playoffs. Rules, checked before any
add/drop is suggested:
 1. Depth: never drop the last backup at QB/RB/WR/TE. After the move each position keeps starters + 1
    (TE: starters only, a second TE is optional), and RB+WR+TE together keep the starters plus FLEX plus 1.
    A move that makes depth worse than that is refused (a position already short is not made shorter).
 2. Gain: the add must start this week (beat the weakest starter at a slot he can fill) or beat the dropped player's
    rest-of-season PPG. Otherwise: no move.
 3. Rental: an add whose rest-of-season PPG is under 75% of this week's projection (a teammate is out, a one-week role)
    is flagged as a one-week rental, and it must start this week to be worth it.
 4. Keep list: positions Scott keeps (data/input/waiver_keep.json: backup QB and RBs) are never dropped.
"""
from __future__ import annotations

import json

from ffmodel.config import DATA, load_leagues

SKILL = ("QB", "RB", "WR", "TE")
RENTAL = 0.75


def keep_rules(league: str) -> dict:
    """{"QB": "backup", "RB": "all"} = never drop a QB who is not the starter, never drop an RB."""
    p = DATA / "input" / "waiver_keep.json"
    return json.loads(p.read_text()).get(league, {}) if p.exists() else {}


def _starters(names, pos, wk, slots):
    """Best legal lineup by this week's projection: {name: slot}."""
    left = sorted(names, key=lambda n: -wk.get(n, 0))
    out = {}
    for s in SKILL:
        for n in [n for n in left if pos.get(n) == s][: slots.get(s, 0)]:
            out[n] = s
    flex = [n for n in left if n not in out and pos.get(n) in ("RB", "WR", "TE")][: slots.get("FLEX", 0)]
    out.update({n: "FLEX" for n in flex})
    return out


def check_move(roster, adds, drops, pos, wk, ros, league="burbs", keep=None):
    """roster: names; pos: {name: pos}; wk: {name: this week's projection}; ros: {name: rest-of-season PPG}.
    Returns (problems, notes). Any problem = recommend no move."""
    slots = load_leagues()[league]["roster"]
    keep = keep_rules(league) if keep is None else keep
    new = [n for n in roster if n not in drops] + [a for a in adds if a not in roster]
    bad, notes = [], []
    cnt = lambda ns, p: sum(pos.get(n) == p for n in ns)

    # 4. keep list
    lineup_now = _starters(roster, pos, wk, slots)
    for d in drops:
        rule = keep.get(pos.get(d))
        if rule == "all" or (rule == "backup" and d not in lineup_now):
            bad.append(f"{d}: Scott keeps his {pos.get(d)}s ({rule}); never drop")

    # 1. depth
    for p in SKILL:
        need = slots.get(p, 0) + (0 if p == "TE" else 1)
        before, after = cnt(roster, p), cnt(new, p)
        if after < need and after < before:
            bad.append(f"drops a {p} below starters + 1 ({after} left, need {need}): that was the last backup {p}")
    need = sum(slots.get(p, 0) for p in ("RB", "WR", "TE", "FLEX")) + 1
    sk = lambda ns: sum(pos.get(n) in ("RB", "WR", "TE") for n in ns)
    if sk(new) < need and sk(new) < sk(roster):
        bad.append(f"RB/WR/TE depth {sk(new)} after the move, need {need} (starters + FLEX + 1)")

    # 2 + 3. gain and rentals
    lineup_new = _starters(new, pos, wk, slots)
    for a in adds:
        starts = a in lineup_new
        w, r = wk.get(a, 0), ros.get(a, 0)
        best_drop = max((ros.get(d, 0) for d in drops if pos.get(d) in SKILL), default=0)
        rental = w > 0 and r < RENTAL * w
        if rental:
            notes.append(f"{a}: one-week rental (rest of season {r:.1f} vs {w:.1f} this week)")
        if rental and not starts:
            bad.append(f"{a} is a one-week rental and would not start this week: no gain")
        elif not starts and r <= best_drop:
            bad.append(f"{a} would not start this week and his rest of season ({r:.1f}) does not beat the drop ({best_drop:.1f})")
        if starts:
            notes.append(f"{a} starts this week ({lineup_new[a]})")
    return bad, notes

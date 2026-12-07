"""Burbs roster ledger: the latest pasted rosters file plus confirmed moves since then.

data/input/burbs_my_moves.csv: action (add / drop / ir),Player,Pos[,Team]  (Team defaults to Scott's "Gin and Jews").
Every script that reads Burbs rosters (check_rules, trade_finder, playoff_sim) goes through apply(), so a
confirmed move is entered once and used everywhere. A newer pasted rosters file replaces the ledger: clear it then.

Since Dec 7 2026 the shared decisions log is read too: /mnt/project-files/ff-model/decisions/moves_2026.csv
(date_et,league,action,player,pos,nfl_team,partner,faab_bid,status,source,note), written by any thread when Scott
confirms a move. Only rows with league=burbs and status=confirmed are applied; add / trade_in -> add, drop -> drop,
trade_out -> moves to the partner team, ir -> IR slot, activate -> bench. Every move is idempotent, so a row that a
newer pasted rosters file already shows changes nothing.
"""
import os
from pathlib import Path

import pandas as pd

from ffmodel.config import DATA

ME = "Gin and Jews"
DECISIONS = Path(os.environ.get("FF_PROJECT_DIR", "/mnt/project-files/ff-model")) / "decisions" / "moves_2026.csv"
_MAP = {"add": "add", "trade_in": "add", "drop": "drop", "trade_out": "trade_out", "ir": "ir", "activate": "activate"}


def decision_moves(path: Path | None = None) -> pd.DataFrame:
    """Confirmed Burbs moves from the shared decisions log, in ledger form (action,Player,Pos,Team,Partner)."""
    p = path or DECISIONS
    cols = ["action", "Player", "Pos", "Team", "Partner"]
    if not p.exists():
        return pd.DataFrame(columns=cols)
    d = pd.read_csv(p, dtype=str).fillna("")
    d = d[(d.league.str.lower() == "burbs") & (d.status.str.lower() == "confirmed") & d.action.isin(_MAP.keys())]
    return pd.DataFrame({"action": d.action.map(_MAP), "Player": d.player, "Pos": d.pos, "Team": ME,
                         "Partner": d.partner}, columns=cols).reset_index(drop=True)


def moves(decisions: Path | None = None) -> pd.DataFrame:
    p = DATA / "input" / "burbs_my_moves.csv"
    m = pd.read_csv(p).fillna("") if p.exists() else pd.DataFrame(columns=["action", "Player", "Pos", "Team"])
    if "Team" not in m.columns:
        m["Team"] = ""
    m["Team"] = m["Team"].replace("", ME)
    m["Partner"] = ""
    d = decision_moves(decisions)
    if len(d):
        m = pd.concat([m, d], ignore_index=True).drop_duplicates(["action", "Player", "Team"], keep="last")
    return m.reset_index(drop=True)


def apply(roster: pd.DataFrame, decisions: Path | None = None) -> pd.DataFrame:
    """roster: Team,Slot,Player,... (a pasted Burbs rosters file). Returns it with the ledger moves applied."""
    r = roster.copy()
    for m in moves(decisions).itertuples():
        if m.action == "drop":
            r = r[~((r.Team == m.Team) & (r.Player == m.Player))]
        elif m.action == "add":
            r = r[r.Player != m.Player]   # a player can only be on one team
            row = {c: "" for c in r.columns}
            row.update({"Team": m.Team, "Slot": "BN", "Player": m.Player})
            r = pd.concat([r, pd.DataFrame([row])], ignore_index=True)
        elif m.action == "ir":   # moved to an IR slot: stays on the team, frees a bench spot
            r.loc[(r.Team == m.Team) & (r.Player == m.Player), "Slot"] = "IR"
        elif m.action == "activate":   # back from IR to the bench
            r.loc[(r.Team == m.Team) & (r.Player == m.Player), "Slot"] = "BN"
        elif m.action == "trade_out":   # goes to the trade partner
            mask = (r.Team == m.Team) & (r.Player == m.Player)
            if m.Partner:
                r.loc[mask, ["Team", "Slot"]] = [m.Partner, "BN"]
            else:
                r = r[~mask]
    return r.reset_index(drop=True)

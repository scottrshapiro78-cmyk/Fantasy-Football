import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ffmodel import ledger  # noqa: E402

HDR = "date_et,league,action,player,pos,nfl_team,partner,faab_bid,status,source,note\n"


def test_decisions_log_applies_only_confirmed_burbs_moves(tmp_path):
    p = tmp_path / "moves_2026.csv"
    p.write_text(HDR
                 + "2026-12-03,burbs,add,New Guy,RB,BUF,,,confirmed,t,\n"
                 + "2026-12-03,burbs,bid,Bid Guy,RB,SF,,7,unknown,t,\n"
                 + "2026-12-03,cbs,add,Cbs Guy,WR,,,,confirmed,t,\n"
                 + "2026-12-03,burbs,trade_out,Old WR,WR,,Rivals,,confirmed,t,\n"
                 + "2026-12-03,burbs,drop,Cut Guy,TE,,,,recommended,t,\n")
    roster = pd.DataFrame({"Team": [ledger.ME, ledger.ME, "Rivals"], "Slot": ["BN", "WR", "RB"],
                           "Player": ["Cut Guy", "Old WR", "Their RB"]})
    out = ledger.apply(roster, decisions=p)
    mine = set(out[out.Team == ledger.ME].Player)
    assert "New Guy" in mine and "Cut Guy" in mine          # confirmed add applied; recommended drop ignored
    assert "Bid Guy" not in set(out.Player) and "Cbs Guy" not in set(out.Player)
    assert out.loc[out.Player == "Old WR", "Team"].item() == "Rivals"
    assert len(ledger.apply(out, decisions=p)) == len(out)  # idempotent


def test_missing_decisions_log_is_fine(tmp_path):
    assert ledger.decision_moves(tmp_path / "nope.csv").empty

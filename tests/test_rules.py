import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import check_rules as c

POS = {"Lawrence": "QB", "Dak": "QB", "W": "RB", "T": "RB", "Wa": "RB", "J": "RB", "McG": "RB", "L": "WR", "M": "WR",
       "Ty": "WR", "O": "WR", "B": "TE", "Bass": "K", "MIN": "DEF", "Ges": "TE"}


def test_plan_cannot_drop_only_kicker():
    assert any("no K" in x for x in c.check_plan(list(POS), ["Ges"], ["Bass"], POS))


def test_plan_ok_when_dropping_spare_rb():
    assert c.check_plan([p for p in POS if p != "Ges"], ["Ges"], ["McG"], POS) == []


def test_keep_list_loaded():
    assert {"Rico Dowdle", "Emmett Johnson"} <= c.keep_list()


def test_lineup_check_counts_byes_and_kicker():
    # Week 11: ATL (London) is on bye, so dropping Meyers leaves 2 WRs; dropping Bass leaves no K.
    assert any("WR" in x for x in c.plan_lineup_check([], ["Jakobi Meyers"], 11))
    assert any("K" in x for x in c.plan_lineup_check([], ["Tyler Bass"], 11))
    assert c.plan_lineup_check(["Mike Gesicki"], ["Dak Prescott"], 11) == []


def test_preflight_slate_match(tmp_path):
    import preflight
    games = {"JAX": {"opp": "TEN"}, "TEN": {"opp": "JAX"}, "CIN": {"opp": "NO"}, "NO": {"opp": "CIN"}}
    f = tmp_path / "x.csv"
    f.write_text('Rank,Player,Team,Matchup,Points\n1,"A",JAX,"v TEN",20\n2,"B",CIN,"v NO",19\n')
    assert preflight.slate_match(f, games) == 1.0
    f.write_text('Rank,Player,Team,Matchup,Points\n1,"A",JAX,"@ KC",20\n2,"B",CIN,"v NO",19\n')
    assert preflight.slate_match(f, games) == 0.5
    f.write_text("player,pos,nfl,fp_pts\nA,QB,JAX,20\n")
    assert preflight.slate_match(f, games) is None

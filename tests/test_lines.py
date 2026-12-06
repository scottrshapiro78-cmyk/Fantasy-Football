"""ffmodel.lines: ESPN scoreboard odds -> nflverse-convention lines (shapes copied from the Dec 6 2026 feed)."""
import polars as pl

from ffmodel import lines


def _event(home, away, details, home_line, total, open_home="+3.5", open_total="o47.5", status="STATUS_SCHEDULED"):
    return {"id": "1", "date": "2026-12-06T18:00Z",
            "competitions": [{"status": {"type": {"name": status}},
                              "competitors": [{"homeAway": "home", "team": {"abbreviation": home}},
                                              {"homeAway": "away", "team": {"abbreviation": away}}],
                              "odds": [{"provider": {"displayName": "DraftKings", "priority": 1}, "details": details,
                                        "overUnder": total, "spread": lines._line(home_line),
                                        "pointSpread": {"home": {"close": {"line": home_line}, "open": {"line": open_home}}},
                                        "total": {"over": {"close": {"line": f"o{total}"}, "open": {"line": open_total}}}}]}]}


def test_away_favourite():  # DET -6.5 at ATL: home line +6.5 -> nflverse spread_line -6.5
    r = lines.parse_event(_event("ATL", "DET", "DET -6.5", "+6.5", 54.5))
    assert (r["spread_line"], r["total_line"], r["open_spread_line"], r["open_total_line"]) == (-6.5, 54.5, -3.5, 47.5)
    assert lines.implied(r["spread_line"], r["total_line"]) == (24.0, 30.5)


def test_home_favourite_and_team_codes():  # CHI -3 vs JAX; WSH -> WAS
    r = lines.parse_event(_event("CHI", "WSH", "CHI -3", "-3", 42.5))
    assert r["spread_line"] == 3.0 and r["away_team"] == "WAS"


def test_sign_mismatch_is_dropped():
    r = lines.parse_event(_event("CHI", "JAX", "JAX -3", "-3", 42.5))
    assert r["spread_line"] is None and "sign check failed" in r["note"]


def test_pick_and_no_odds():
    r = lines.parse_event(_event("CHI", "JAX", "EVEN", "PK", 40.5))
    assert r["spread_line"] == 0.0
    e = _event("LA", "KC", "", None, None, status="STATUS_FINAL")
    e["competitions"][0]["odds"] = []
    r = lines.parse_event(e)
    assert r["spread_line"] is None and r["total_line"] is None


def test_apply_only_this_week():
    sch = pl.DataFrame({"week": [13, 14], "home_team": ["ATL", "ATL"], "spread_line": [-3.0, 1.0], "total_line": [47.0, 44.0]})
    out = lines.apply(sch, [{"home_team": "ATL", "spread_line": -6.5, "total_line": 54.5}], 13)
    assert out["spread_line"].to_list() == [-6.5, 1.0] and out["total_line"].to_list() == [54.5, 44.0]


def test_team_view():
    r = {"home_team": "ATL", "away_team": "DET", "spread_line": -6.5, "total_line": 54.5, "open_spread_line": -3.5,
         "open_total_line": 47.5, "home_implied": 24.0, "away_implied": 30.5, "source": "ESPN/DraftKings",
         "fetched": "2026-12-06 12:30 ET", "note": ""}
    v = lines.team_view(r, "DET")
    assert v["quote"] == -6.5 and v["implied"] == 30.5 and v["move_since_open"] == 5.0
    assert lines.label(r, "DET").startswith("DET -6.5, O/U 54.5 (open -3.5, 47.5)")

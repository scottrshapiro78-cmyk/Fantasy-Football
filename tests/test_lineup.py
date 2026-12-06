from ffmodel import lineup


def test_qb_gets_nothing():
    r = {"rb1": True, "wr1": True, "wr2": True, "te1": True, "ol_out": 3, "lt": True}
    assert lineup.share("QB", r) == 0.0


def test_wr_effects_add_up():
    r = {"wr2": True, "wr2_name": "jakobimeyers", "te1": True, "te1_name": "brentonstrange", "ol_out": 2, "lt": True}
    assert abs(lineup.share("WR", r, "brianthomas") - (0.079 + 0.036 - 0.057 - 0.043)) < 1e-9


def test_missing_player_gets_no_bump_for_himself():
    r = {"wr2": True, "wr2_name": "jakobimeyers", "te1": False, "ol_out": 0, "lt": False}
    assert lineup.share("WR", r, "jakobimeyers") == 0.0


def test_one_lineman_out_is_not_two():
    assert lineup.share("RB", {"ol_out": 1}) == 0.0
    assert lineup.share("RB", {"ol_out": 2}) == -0.055


def test_in_projection_per_scotts_dec6_call():
    assert lineup.LINEUP_IN_PROJ is True

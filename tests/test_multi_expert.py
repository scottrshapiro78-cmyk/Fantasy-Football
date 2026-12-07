import pandas as pd
import polars as pl

from ffmodel import expert


def _df():
    return pl.DataFrame({"player_id": ["a", "b", "c"], "position": ["WR"] * 3,
                         "player_display_name": ["Al Ace", "Bo Bee Jr.", "Cy Cee"], "raw": [20.0, 15.0, 10.0]})


def test_multi_blend_defers_when_model_above_and_keeps_quarter_when_below():
    ecr = pl.DataFrame({"player_id": ["a", "b", "c"], "ecr": [3.0, 2.0, 1.0]})  # experts: reverse order
    fbg = pd.DataFrame({"k": ["alace", "bobee", "cycee"], "pos": "WR", "val": [1.0, 2.0, 3.0]})
    d, note = expert.multi_blend(_df(), "raw", ecr, {"fbg": fbg})
    r = dict(zip(d["player_id"], d["raw"]))
    assert "multi-expert" in note
    assert r["a"] == 10.0  # model 20 above expert avg 10 -> expert avg
    assert r["b"] == 15.0
    assert r["c"] == 0.25 * 10 + 0.75 * 20  # model below -> 25% model
    assert d["n_experts"].to_list() == [2, 2, 2]


def test_multi_blend_falls_back_to_fp_only_with_one_source():
    ecr = pl.DataFrame({"player_id": ["a", "b", "c"], "ecr": [1.0, 2.0, 3.0]})
    d, note = expert.multi_blend(_df().with_columns(pl.lit(1.0).alias("play")), "raw", ecr, {})
    assert "FantasyPros only" in note and d["raw"].to_list() == [20.0, 15.0, 10.0]

from ffmodel import weather as w


def game(**k):
    r = {"indoor": False, "wind_mph": None, "gust_mph": None, "precip_chance": None, "temp_f": None,
         "condition": None, "source": "test", "fetched": "2026-12-06 11:00 ET", "note": ""}
    r.update(k)
    return r


def test_indoor_is_zero():
    assert w.share("QB", game(indoor=True, precip_chance=100)) == 0.0
    assert w.label(game(indoor=True)) == "indoor"


def test_missing_forecast_is_none_not_zero():
    assert w.share("QB", None) is None
    assert w.share("QB", game()) is None  # outdoor, nothing known: never guess


def test_rain_scaled_by_chance():
    assert abs(w.share("QB", game(precip_chance=50, gust_mph=5)) - 0.5 * w.EFFECT["QB"]["wet"]) < 1e-9


def test_wind_bins_and_low_gusts():
    assert w.share("K", game(wind_mph=18, precip_chance=0)) == w.EFFECT["K"]["w15"]
    assert w.share("WR", game(wind_mph=12, precip_chance=0)) == w.EFFECT["WR"]["w10"]
    assert w.share("WR", game(gust_mph=8, precip_chance=0)) == 0.0  # gusts under 10: sustained wind is too
    assert w.share("RB", game(wind_mph=25, precip_chance=100)) == 0.0


def test_bad_weather_flag():
    assert w.is_bad(game(wind_mph=16))
    assert w.is_bad(game(gust_mph=20))  # sustained unknown, gusts 15+: flag to check
    assert not w.is_bad(game(wind_mph=8, gust_mph=20))
    assert w.is_bad(game(precip_chance=60))
    assert w.is_bad(game(temp_f=20))
    assert "BAD WEATHER" in w.label(game(precip_chance=90, condition="Rain"))
    assert "[test, 2026-12-06 11:00 ET]" in w.label(game(precip_chance=0))

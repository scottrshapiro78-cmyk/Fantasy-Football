"""Dec 12 2026: the CBS Sampson-for-Lemon suggestion Scott declined must now be refused."""
from ffmodel.waivers import check_move

# Scott's CBS week 14 roster (Yahoo paste Dec 12) with model week 14 Wk Proj and ROS PPG (Dec 12 builds).
POS = {"Lawrence": "QB", "Walker": "RB", "Charbonnet": "RB", "Hampton": "RB", "Tuten": "RB", "Hill": "RB",
       "EJohnson": "RB", "Rodriguez": "RB", "Wilson": "WR", "Meyers": "WR", "Lemon": "WR", "Likely": "TE",
       "Bass": "K", "DEN": "DEF", "Sampson": "RB", "Milton": "QB", "Tucker": "WR", "Dak": "QB"}
WK = {"Lawrence": 18.0, "Walker": 19.4, "Charbonnet": 14.1, "Hampton": 12.7, "Tuten": 8.6, "Hill": 9.0, "EJohnson": 8.3,
      "Rodriguez": 6.0, "Wilson": 13.1, "Meyers": 12.2, "Lemon": 8.3, "Likely": 10.7, "Sampson": 11.9, "Milton": 17.3,
      "Tucker": 8.3, "Dak": 0}
ROS = {"Lemon": 7.6, "Sampson": 7.4, "Rodriguez": 7.0, "Hill": 6.8, "Milton": 13.0, "Tucker": 8.1, "Dak": 20.0}
CBS = [n for n in POS if n not in ("Sampson", "Milton", "Tucker", "Dak")]
KEEP = {"QB": "backup", "RB": "all"}


def test_sampson_for_lemon_refused():
    bad, notes = check_move(CBS, ["Sampson"], ["Lemon"], POS, WK, ROS, "cbs", KEEP)
    assert any("last backup WR" in b for b in bad)
    assert any("rental" in b for b in bad) and any("rental" in n for n in notes)


def test_keep_list_rbs_never_dropped():
    bad, _ = check_move(CBS, ["Tucker"], ["Rodriguez"], POS, WK, ROS, "cbs", KEEP)
    assert any("keeps his RBs" in b for b in bad)


def test_backup_qb_kept_but_upgrade_that_starts_is_ok():
    burbs = ["Lawrence", "Dak", "Walker", "Tuten", "Wilson", "Meyers", "Lemon", "Tucker", "Likely", "Bass", "DEN"]
    bad, _ = check_move(burbs, ["Milton"], ["Dak"], POS, WK, ROS, "burbs", KEEP)
    assert any("keeps his QBs" in b for b in bad)


def test_add_that_starts_passes():
    # Swap a bench WR for a WR who would start: passes depth (WR count unchanged) and gain.
    pos = dict(POS, Star="WR"); wk = dict(WK, Star=15.0); ros = dict(ROS, Star=14.0)
    bad, notes = check_move(CBS, ["Star"], ["Lemon"], pos, wk, ros, "cbs", KEEP)
    assert bad == [] and any("starts this week" in n for n in notes)

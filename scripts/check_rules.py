"""Standing rules for Scott's leagues, checked automatically. Exit 1 on any violation.

PYTHONPATH=src python3 scripts/check_rules.py [week=11]
Rules (add new ones here and in docs/rules.md; weekly_refresh.py and trade_finder.py call this):
 1. Keep-list (data/input/trade_keep.txt) players never appear in a trade's "You give" or "Drop" column.
 2. Injured players (Out / IR / Doubtful / Out for season) are never offered in a trade.
 3. Every player Scott gave news on (a note containing "Scott" in data/input/news_2026.tsv) carries that status
    in the rankings (his word outranks the feed until a newer official report).
 6. Add/drop plans are tested week by week with byes and injuries: `check_rules.py plan <week> "adds" "drops"`.
 7. Add/drop guard (Dec 12): `check_rules.py waiver <league> <week> "adds" "drops"`: keep a backup at every position,
    the add must start or beat the drop rest of season, one-week rentals flagged, Scott's keep positions (backup QB, RBs).
 5. No stale injury news (return date long past).
 4. Add/drop plans (check_plan) must fit the Yahoo roster: 1 QB 2 RB 3 WR 1 TE 1 FLEX 1 K 1 DEF + 5 BN (+1 IR),
    never leave the lineup without a K, DEF, TE or QB, and never drop a keep-list player.
"""
import sys

import pandas as pd

from ffmodel.config import DATA, load_leagues

OUT = ("Out", "Injured Reserve", "Doubtful", "IR / PUP / suspended", "Out for season")


def keep_list():
    p = DATA / "input" / "trade_keep.txt"
    return {l.strip() for l in p.read_text().splitlines() if l.strip() and not l.startswith("#")} if p.exists() else set()


def check_trades(week):
    f = DATA / "output" / f"trades_burbs_2026_wk{week}_playoffs.xlsx"
    if not f.exists():
        return []
    ros = pd.read_excel(DATA / "output" / f"ros_2026_wk{week}_burbs.xlsx", sheet_name="Overall").set_index("Player")
    bad = []
    for sheet in ("Best for you", "Most balanced"):
        d = pd.read_excel(f, sheet_name=sheet).fillna("")
        for r in d.itertuples():
            for p in [x for x in str(r._2).split(" + ")] + ([r.Drop] if r.Drop else []):
                if p in keep_list():
                    bad.append(f"keep-list player {p} in trade ({r.Partner})")
            for p in str(r._2).split(" + "):
                if p in ros.index and str(ros.loc[p, "Status"]) in OUT:
                    bad.append(f"injured player {p} offered ({r.Partner})")
    return sorted(set(bad))


def check_scott_news(week):
    news = pd.read_csv(DATA / "input" / "news_2026.tsv", sep="\t").fillna("")
    ros = pd.read_excel(DATA / "output" / f"ros_2026_wk{week}_burbs.xlsx", sheet_name="Overall").set_index("Player")
    bad = []
    for r in news[news.Note.str.contains("Scott")].itertuples():
        got = str(ros.loc[r.Player, "Status"]) if r.Player in ros.index else r.Status
        if got == "Out for season" and r.Status in ("Out", "Injured Reserve") and r.Return in ("Feb 15", "Jan 15"):
            continue  # same thing: out through the end of the season
        if got != r.Status:
            bad.append(f"{r.Player}: Scott news says {r.Status}, rankings show {got}")
    return bad


def check_stale(week):
    """Rule 5: a status with a return date already past (before this week's first game) must not still say Out/Questionable."""
    import datetime as dt
    news = pd.read_csv(DATA / "input" / "news_2026.tsv", sep="\t").fillna("")
    bad = []
    mons = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    # the week's first game day: Thursday; news rows whose return date is more than 6 days before it are stale
    import nflreadpy as nfl, polars as pl
    first = min(nfl.load_schedules([2026]).filter(pl.col("week") == week)["gameday"].to_list())
    first = dt.date.fromisoformat(first)
    # only players someone owns matter; before this week's roster paste arrives, use the newest earlier one
    rfiles = sorted((DATA / "input").glob("burbs_rosters_2026wk*.csv"), key=lambda p: int(p.stem.split("wk")[1]))
    rfiles = [p for p in rfiles if int(p.stem.split("wk")[1]) <= week]
    owned = set(pd.read_csv(rfiles[-1]).Player)
    for r in news[news.Player.isin(owned)].itertuples():
        m = str(r.Return).split()
        if len(m) == 2 and m[0] in mons and r.Status in ("Out", "Questionable", "Doubtful"):
            d = dt.date(2026 + (1 if mons.index(m[0]) < 2 else 0), mons.index(m[0]) + 1, int(m[1]))
            if (first - d).days > 6 and "Scott" not in r.Note:
                bad.append(f"stale news: {r.Player} {r.Status}, return {r.Return} (before {first}), note '{r.Note[:40]}'")
    return bad


def my_roster(week):
    """Roster ledger: base file + moves in data/input/burbs_my_moves.csv (action,Player,Pos). Single source of truth."""
    from ffmodel import ledger
    base = ledger.apply(pd.read_csv(DATA / "input" / f"burbs_rosters_2026wk{week}.csv").fillna(""))
    return list(base[base.Team == ledger.ME].Player)


def my_ir(week):
    """Players of Scott's in an IR slot (ledger action "ir"): on the team, but not counted against the 15 spots."""
    from ffmodel import ledger
    base = ledger.apply(pd.read_csv(DATA / "input" / f"burbs_rosters_2026wk{week}.csv").fillna(""))
    return set(base[(base.Team == ledger.ME) & (base.Slot == "IR")].Player)


def check_plan(roster, adds, drops, pos, league="burbs"):
    """roster: list of player names; pos: {name: position}. Returns a list of violations."""
    slots = load_leagues()[league]["roster"]
    new = [p for p in roster if p not in drops] + list(adds)
    bad = [f"cannot drop keep-list player {p}" for p in drops if p in keep_list()]
    cap = sum(v for k, v in slots.items() if k != "IR") + 0
    if len(new) > cap:
        bad.append(f"roster {len(new)} > {cap} spots")
    for need, n in (("QB", 1), ("TE", 1), ("K", 1), ("DEF", 1)):
        if sum(pos.get(p) == need for p in new) < n:
            bad.append(f"no {need} left after the move")
    if sum(pos.get(p) == "RB" for p in new) < 2 or sum(pos.get(p) == "WR" for p in new) < 3:
        bad.append("not enough RB/WR to fill the lineup")
    return bad


def plan_lineup_check(adds, drops, week, horizon=2):
    """Rule 6: after the add/drop, each of the next `horizon` weeks must still field a full legal starting lineup from
    players who are NOT on bye and NOT Out/IR/Doubtful. Returns a list of violations (empty = ok)."""
    import nflreadpy as nfl, polars as pl
    ros = pd.read_excel(DATA / "output" / f"ros_2026_wk{week}_burbs.xlsx", sheet_name="Overall").set_index("Player")
    sch = nfl.load_schedules([2026]).filter(pl.col("game_type") == "REG")
    cur = [p for p in my_roster(week) if p not in drops] + [a for a in adds if a not in my_roster(week)]
    slots = load_leagues()["burbs"]["roster"]
    bad = [f"cannot drop keep-list player {p}" for p in drops if p in keep_list()]
    cap = sum(v for k, v in slots.items() if k != "IR")
    ir = my_ir(week)
    if len([p for p in cur if p not in ir]) > cap:
        bad.append(f"roster {len([p for p in cur if p not in ir])} > {cap} spots (IR slot not counted)")
    if len(ir) > slots.get("IR", 0):
        bad.append(f"{len(ir)} players in IR slots, league allows {slots.get('IR', 0)}")
    for w in range(week, week + horizon):
        playing = set(sch.filter(pl.col("week") == w)["home_team"].to_list() + sch.filter(pl.col("week") == w)["away_team"].to_list())
        ok = {}
        for p in cur:
            if p not in ros.index:
                continue
            r = ros.loc[p]
            if r["Team"] in playing and str(r["Status"]) not in OUT:
                ok.setdefault(r["Pos"], []).append(p)
        for pos, n in (("QB", 1), ("RB", 2), ("WR", 3), ("TE", 1), ("K", 1), ("DEF", 1)):
            if len(ok.get(pos, [])) < n:
                bad.append(f"week {w}: only {len(ok.get(pos, []))} available {pos} (need {n}); byes/injuries counted")
        flex = len(ok.get("RB", [])) - 2 + len(ok.get("WR", [])) - 3 + len(ok.get("TE", [])) - 1
        if flex < 1:
            bad.append(f"week {w}: no player left for FLEX")
    return bad


def check_ghosts(week):
    """A skill player ranked with ROS PPG >= 6, no 2026 games and no injury/backup label has no usable team or role data."""
    out = []
    f = DATA / "output" / f"ros_2026_wk{week}_burbs.xlsx"
    if not f.exists():
        return out
    d = pd.read_excel(f, sheet_name="Overall")
    ok = ("Injured", "Out", "Backup", "IR", "Suspend")
    z = d[(d["Games Played"].fillna(0) == 0) & (d["ROS PPG"] >= 6) & d.Pos.isin(["RB", "WR", "TE"])]
    for _, r in z.iterrows():
        if not any(k in str(r["Status"]) for k in ok):
            out.append(f"{r['Player']} ({r['Team']}) is ranked at {r['ROS PPG']} PPG with no 2026 games and no injury label: team/role data unverified")
    return out


def check_qb_context(week):
    """Rule 12: the weekly file carries the QB Context fact column."""
    f = DATA / "output" / f"weekly_2026_wk{week}_burbs.xlsx"
    if f.exists() and "QB Context" not in pd.read_excel(f, sheet_name="Overall", nrows=1).columns:
        return [f"{f.name} has no QB Context column (rule 12)"]
    return []


def facts(name, season=2026):
    """Rule 12: game-by-game log (QB who started each game, points, targets/carries) to check before stating a player fact."""
    import polars as pl
    w = pl.read_parquet(DATA / "processed" / "player_weeks.parquet").filter(pl.col("season") == season)
    qb = (w.filter(pl.col("position") == "QB").sort("attempts", descending=True, nulls_last=True)
            .group_by("team", "week").agg(pl.col("player_display_name").first().alias("starting_qb")))
    me = w.filter(pl.col("player_display_name").str.to_lowercase().str.contains(name.lower()))
    print(me.join(qb, on=["team", "week"], how="left").select("player_display_name", "team", "week", "starting_qb", "targets", "carries",
          "fpts_burbs", "fpts_cbs").sort("player_display_name", "week").to_pandas().to_string(index=False))


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "preflight":
    # Rule 15: python scripts/check_rules.py preflight <cbs|burbs> "Player A,Player B"  (see scripts/preflight.py)
    import preflight
    sys.exit(preflight.main(sys.argv[2:]))

if __name__ == "__main__" and len(sys.argv) > 2 and sys.argv[1] == "facts":
    facts(sys.argv[2]); sys.exit(0)

if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "waiver":
    # Add/drop guard (Dec 12 2026): python scripts/check_rules.py waiver <burbs|cbs> <week> "Add1" "Drop1" [roster csv]
    # Roster: Scott's team from my_rosters_current.csv (project folder). See src/ffmodel/waivers.py for the rules.
    from pathlib import Path
    from ffmodel.waivers import check_move
    lg, wk = sys.argv[2], int(sys.argv[3])
    adds = [x for x in sys.argv[4].split(",") if x]; drops = [x for x in sys.argv[5].split(",") if x]
    rf = Path(sys.argv[6]) if len(sys.argv) > 6 and not sys.argv[6].startswith("--") else Path("/mnt/project-files/ff-model/my_rosters_current.csv")
    if len(sys.argv) > 6 and not sys.argv[6].startswith("--"):
        r = pd.read_csv(rf); r = r[r.league == lg]
    else:
        # Roster freshness gate (Dec 15): a roster not confirmed this NFL week blocks any add/drop answer
        from ffmodel.roster_check import current
        r, stale, rnotes = current(lg, wk)
        for n in rnotes:
            print("ROSTER:", n)
        for b in stale:
            print("BLOCKER:", b)
        if stale and "--roster-ok" not in sys.argv:
            print("blocked: get Scott's current roster before suggesting any add or drop")
            sys.exit(2)
    w = pd.read_excel(DATA / "output" / f"weekly_2026_wk{wk}_{lg}.xlsx", sheet_name="Overall")
    o = pd.read_excel(DATA / "output" / f"ros_2026_wk{wk}_{lg}.xlsx", sheet_name="Overall")
    pos = dict(zip(r.player, r.pos)) | {a: w.set_index("Player").Pos.get(a) for a in adds}
    bad, notes = check_move(list(r.player), adds, drops, pos, dict(zip(w.Player, w["Wk Proj"])), dict(zip(o.Player, o["ROS PPG"])), lg)
    for n in notes:
        print("NOTE:", n)
    for b in bad:
        print("MOVE PROBLEM:", b)
    print("move ok" if not bad else f"{len(bad)} problem(s): recommend NO move")
    sys.exit(1 if bad else 0)

if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "plan":
    # python scripts/check_rules.py plan <week> "Add1,Add2" "Drop1,Drop2"
    wk = int(sys.argv[2]); adds = [x for x in sys.argv[3].split(",") if x]; drops = [x for x in sys.argv[4].split(",") if x]
    res = plan_lineup_check(adds, drops, wk)
    for r in res:
        print("PLAN VIOLATION:", r)
    print("plan ok" if not res else f"{len(res)} problem(s): do NOT give this advice")
    sys.exit(1 if res else 0)

if __name__ == "__main__":
    wk = int(sys.argv[1]) if len(sys.argv) > 1 else 11
    problems = check_trades(wk) + check_scott_news(wk) + check_stale(wk) + check_ghosts(wk) + check_qb_context(wk)
    for p in problems:
        print("RULE VIOLATION:", p)
    print("rules ok" if not problems else f"{len(problems)} rule violation(s)")
    sys.exit(1 if problems else 0)

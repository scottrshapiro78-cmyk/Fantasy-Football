"""Weekly rankings (start/sit) for one week, both leagues.

PYTHONPATH=src python3 scripts/build_weekly.py [season=2026] [week=9]
Writes data/output/weekly_<season>_wk<week>_<league>.xlsx: Overall, QB, RB, WR, TE, K, DEF, FLEX, Notes, Column Guide.

Week projection = ROS PPG with the rest-of-season schedule taken out (talent + role + this season so far)
  + MATCH[pos] x this opponent's points allowed to the position vs expectation (this season)
  + VEGAS[pos] x (team's implied points this week - its average implied points this season)
then x chance he plays (injury report / roster status). Weights fitted on 2021-2025 weeks 5-17
(scratch backtest): matchups and lines move weekly scoring a little; defenses the most.
"""
import datetime as _dt
import sys

import polars as pl
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill

from ffmodel import data, expert, fillin, freshness, lineup, lines, playchance, ros, state, weather
from ffmodel.board import _tiers
from ffmodel.config import DATA, load_leagues
from ffmodel.guide import GUIDE, add_guide
from ffmodel.opponent import defense_effects
from ffmodel.ros import dst_weeks

season = int(sys.argv[1]) if len(sys.argv) > 1 else 2026
week = int(sys.argv[2]) if len(sys.argv) > 2 else 9
thru = week - 1
# Questionable tags come from the current week's injury report; for a week beyond the next game week they are stale, so no discount
_last = pl.read_parquet(DATA / "processed" / "player_weeks.parquet").filter(pl.col("season") == season)["week"].max()
FUTURE = week > _last + 1
POS = ["QB", "RB", "WR", "TE", "K", "DEF"]
MATCH = {"QB": 1.0, "RB": 0.45, "WR": 0.35, "TE": 0.55, "K": 0.0, "DEF": 0.5}
VEGAS = {"QB": 0.0, "RB": 0.075, "WR": 0.0, "TE": 0.075, "K": 0.13, "DEF": -0.25}  # DEF uses the opponent's implied pts
# Questionable QB/RB/WR/TE: fitted chance he plays from ffmodel.playchance (status, practice, body part, position,
# recent missed games, team record; 2009-2025). The flat rates below are kept for kickers and as a fallback.
# Share of Questionable QB/RB/WR/TE (6+ games that season) who played, final injury reports 2018-2025
# (2,933 cases, 64% overall; steady 60-69% every season). Split by last practice of the week.
QUESTIONABLE_PLAY = 0.75  # full practice or no practice note (556 cases)
LIMITED_PLAY = 0.65  # limited last practice (1,924)
DNP_PLAY = 0.45  # did not practice (453)
CONCUSSION_PLAY = 0.50  # questionable with a concussion, not a full practice (53 cases: 43%; full practice 74%)
TIER_SHAPE = {"QB": (24, 5), "RB": (40, 7), "WR": (50, 8), "TE": (20, 5), "K": (16, 3), "DEF": (16, 3)}
# Calibrated weekly QB formula (scripts/study_consensus_misses.py, Nov 26 2026). Replaces base + MATCH + VEGAS for QBs:
#   core = c + b x base + e x matchup + v x (team implied - its season average) + l x (team implied - league average)
#          + q if Questionable (and plays) + ret if he missed his team's last game and is back
# Median regression on 2021-2026 weeks 5-17 (1,596 starter-weeks; leave-one-season-out miss 6.23 -> 6.09, -2.3%, better
# in 5 of 6 seasons). Why: the old formula trusted Base PPG at full strength (fitted slope 0.66: real spread is narrower),
# weighted the defense matchup 1.0 (fitted 0.09: the betting line already prices the defense) and ignored Vegas for QBs
# (fitted: 0.45 per point above the team's usual + 0.21 per point above the league). When the model disagreed with the
# FantasyPros order by 2+ points it was right 45% of the time before, 54% after (2026: 35% -> 71%). Experts are not an input.
# RB / WR / TE tested the same way: RB -0.4%, WR -2.0%, TE 0.0%, start/sit disagreements no better: not adopted (rule 5).
QB_CAL = {"c": 5.287, "base": 0.662, "eff": 0.09, "dimp": 0.445, "lvl": 0.21, "q": -0.791, "ret": -6.055}

TEAMS = {
    "ARI": "Arizona Cardinals", "ATL": "Atlanta Falcons", "BAL": "Baltimore Ravens", "BUF": "Buffalo Bills",
    "CAR": "Carolina Panthers", "CHI": "Chicago Bears", "CIN": "Cincinnati Bengals", "CLE": "Cleveland Browns",
    "DAL": "Dallas Cowboys", "DEN": "Denver Broncos", "DET": "Detroit Lions", "GB": "Green Bay Packers",
    "HOU": "Houston Texans", "IND": "Indianapolis Colts", "JAX": "Jacksonville Jaguars", "KC": "Kansas City Chiefs",
    "LV": "Las Vegas Raiders", "LAC": "Los Angeles Chargers", "LA": "Los Angeles Rams", "MIA": "Miami Dolphins",
    "MIN": "Minnesota Vikings", "NE": "New England Patriots", "NO": "New Orleans Saints", "NYG": "New York Giants",
    "NYJ": "New York Jets", "PHI": "Philadelphia Eagles", "PIT": "Pittsburgh Steelers", "SF": "San Francisco 49ers",
    "SEA": "Seattle Seahawks", "TB": "Tampa Bay Buccaneers", "TEN": "Tennessee Titans", "WAS": "Washington Commanders",
}

sch = data.schedules([season]).filter(pl.col("game_type") == "REG")
# Live betting lines (ffmodel.lines, Dec 6 2026): this week's spread and over/under from ESPN's scoreboard (sportsbook
# partner, with fetch time), replacing the nflverse schedule line, which is only as fresh as nflverse's last update.
# Falls back to the last logged pre-game line, then nflverse, per game; changed lines go to data/tracking/lines_log_<season>.csv.
try:
    LN = lines.fetch_week(season, week, sch)
except Exception as e:  # noqa: BLE001 - fall back to the last snapshot, never guess
    LN = lines.load_snapshot(season, week)
    print(f"LINES: live fetch failed ({str(e)[:80]}); {'using snapshot' if LN else 'nflverse schedule lines'}")
if LN:
    sch = lines.apply(sch, LN, week)
    print(f"LINES: {sum(r['source'].startswith('ESPN/') for r in LN)}/{len(LN)} games live from ESPN; sources: "
          f"{sorted({r['source'].split(' (')[0] for r in LN})}")
LNT = lines.by_team(LN or [])
ln_tbl = pl.DataFrame({"team": list(LNT), "line_label": [lines.label(r, t) for t, r in LNT.items()],
                       "line_move": [lines.team_view(r, t)["move_since_open"] for t, r in LNT.items()]},
                      schema_overrides={"line_move": pl.Float64}) if LNT else None
wk = sch.filter(pl.col("week") == week)
side = lambda t, o, home, imp, oimp: wk.select(pl.col(t).alias("team"), pl.col(o).alias("opp"), pl.lit(home).alias("home"),
                                             "gameday", "gametime", imp.alias("imp"), oimp.alias("opp_imp"))
hi, ai = (pl.col("total_line") + pl.col("spread_line")) / 2, (pl.col("total_line") - pl.col("spread_line")) / 2
games = pl.concat([side("home_team", "away_team", True, hi, ai), side("away_team", "home_team", False, ai, hi)])
allimp = pl.concat([sch.select("week", pl.col("home_team").alias("team"), hi.alias("imp")),
                    sch.select("week", pl.col("away_team").alias("team"), ai.alias("imp"))]).filter(pl.col("week") <= week)
avg_imp = allimp.group_by("team").agg(pl.col("imp").mean().alias("avg_imp"))
lg_imp = float(allimp["imp"].mean())  # league-average implied points this season, weeks <= this one
avg_oimp = pl.concat([sch.select("week", pl.col("home_team").alias("team"), ai.alias("o")),
                      sch.select("week", pl.col("away_team").alias("team"), hi.alias("o"))]).filter(
    pl.col("week") <= week).group_by("team").agg(pl.col("o").mean().alias("avg_oimp"))
games = games.join(avg_imp, on="team").join(avg_oimp, on="team")
games = (games.join(ln_tbl, on="team", how="left") if ln_tbl is not None
         else games.with_columns(pl.lit("no line").alias("line_label"), pl.lit(None, dtype=pl.Float64).alias("line_move")))
byes = sorted(set(sch["home_team"]) - set(games["team"]))

wks = ros._weekly(season).filter(pl.col("week") <= thru)
last3 = (wks.sort("week").group_by("player_id")
            .agg(*[pl.col(f"fpts_{lg}").tail(3).mean().alias(f"l3_{lg}") for lg in ("burbs", "cbs")]))

GUIDE.update({
    "My Team": "Your roster slot (Gin and Jews) from the latest pasted rosters for this league (Burbs: plus confirmed moves). Your players' rows are highlighted yellow.",
    "QB Context": "Fact check, not used in Wk Proj. Who started his team's latest game at QB, how many games this player has played with that QB and his PPG in them, vs his games with other QBs. 'new QB, small sample' = 2 or fewer games with this QB: do not read a trend into it.",
    "Wk Proj": "Projected fantasy points this week, after matchup, Vegas line and the chance he plays. Rank and start/sit on this.",
    "Opp": "This week's opponent ('@' = away).",
    "Kickoff": "Game day and time (ET).",
    "Base PPG": "His rest-of-season points per game before this week's matchup: preseason projection blended with this season's results and recent role.",
    "Matchup Adj": "Points added (+) or taken away (-) by this opponent: how that defense has done this season against his position (run D for RBs, pass D for QB/WR/TE). For a team defense: how many points that offense gives up to defenses.",
    "Team Implied Pts": "Points Vegas expects his team to score this week (from the over/under and spread). For a team defense: points the opponent is expected to score.",
    "Line": "This week's betting line from his team's side: spread (- = favoured), over/under, the opening line, then [source, fetch time]. Live from ESPN's scoreboard feed (its sportsbook partner, DraftKings in 2026) when the file was built; after kickoff the last logged pre-game line; nflverse schedule line only if neither is available (the note says why).",
    "Implied Move": "Change in his team's implied points from the opening line to the line used here (+ = the market expects more scoring). Blank for defenses and when no opening line is given. Every line change seen at a fetch is logged in data/tracking/lines_log_2026.csv.",
    "Vegas Adj": "Points added or taken away because his team's implied total is higher or lower than its usual this season (RB, TE, K, defenses). QBs: 0.45 per point above his team's usual plus 0.21 per point above the league average (Nov 26 2026 refit; the old fit gave QBs none).",
    "Play Chance": "Chance he plays this week: 0% if Out / Doubtful / IR. If Questionable, a fitted chance from what happened to 7,628 listed players 2009-2025: his last practice (full / limited / none), body part (hamstrings and concussions sit more, backs less), position (QBs sit more, WRs less), games he missed in the last 8 weeks and his team's record. Low for practice-squad or players with no games yet.",
    "Teammate Out Adj": "Points added because a teammate may sit this week (weighted by the chance he sits). Backup QB / RB / TE when the starter at his position may sit, and the other WRs when the top WR may sit: his own record in games the starter missed (this season and past seasons), shrunk toward the league average (QB +8.9, RB +5.6, TE +2.0, WR +1.8). The top TE also gets +0.9 when the top WR may sit. If the starting QB may sit, his RBs / WRs / TEs lose a little for the backup (about 0.7% of their PPG per point of QB quality, 2019-2025).",
    "Lineup Out": "Starters on his team who are Out / Doubtful / IR this week (NFL injury report and Sleeper): lead RB (RB1), top two WRs by targets (WR1/WR2), top TE (TE1), the 5 linemen with the most snaps (OL) and the usual left tackle (LT, from depth charts). Questionable players are listed but not counted. 'LT ... not on report' = the left tackle is not listed.",
    "Lineup Out Adj": "Tested effect of the Lineup Out absences on him, in points (2006-2025 study, beyond what the betting line already priced): WRs +7.9% if the WR2 sits, +3.6% if the TE1 sits, -5.7% if 2+ starting linemen sit, -4.3% if the left tackle sits; RBs -5.5% if 2+ starting linemen sit; QBs and TEs no measurable effect. Included in Wk Proj (Scott's Dec 6 2026 call: it cut the miss by under 0.3%, below the rule 5 2% bar, so it is an approved exception).",
    "Last 3 PPG": "Average points in his last 3 games.",
    "Expert Adj": "Change from blending in the experts (Dec 7 2026): FantasyPros consensus plus Scott's Footballguys, Yahoo and RotoBaller files for this week, each put on the model's point scale (their order, the model's numbers) and averaged with equal weights. Model above that average: Wk Proj takes the expert average (model-high calls were right only 41% of the time). Model below: 25% model, 75% experts. Weeks 11-13 held out: miss 5.35 model, 5.26 old FP blend, 5.23 this. With fewer than 2 sources it falls back to the FantasyPros-only blend.",
    "Consensus": "Expert average for this week on the model's scale (all sources in the Experts column; FantasyPros only when it is the one source).",
    "Model - Consensus": "Model projection (before the blend) minus the expert average.",
    "Edge": "Fade = model 2+ points below the experts (model was right about half the time). Model high = 2+ above (right only 25-44%, 41% in weeks 11-13: the blend uses the experts' number).",
    "Experts": "How many expert sources cover this player this week (FantasyPros, Footballguys, Yahoo, RotoBaller).",
    "FantasyPros (model scale)": "FantasyPros consensus order on the model's point scale.",
    "Footballguys (model scale)": "Footballguys order on the model's point scale (Scott's pasted file for this week).",
    "Yahoo (model scale)": "Yahoo order on the model's point scale (Scott's pasted league file for this week).",
    "RotoBaller (model scale)": "RotoBaller position-page order on the model's point scale.",
    "Weather Adj": "Expected change from this game's weather forecast, in points (Dec 6 2026 study, 2006-2025): sustained wind 15+ mph QB -8%, WR -7%, TE -7%, K -9%; wind 10-14 WR -4%; rain or snow (x the chance of it) QB -6%, WR -4%, TE -12%, K -8%; RBs and defenses no change; indoor 0. Blank = no forecast. Included in Wk Proj (Scott's Dec 6 2026 call; it cut the weekly miss under the rule 5 2% bar, so it is an approved exception).",
    "Weather": "Forecast for his game: conditions, temperature, sustained wind (if a source gives it), gusts, chance of precipitation, then [source, fetch time] and notes (e.g. sustained wind unknown). BAD WEATHER = wind 15+ mph (or gusts 15+ with sustained wind unknown), precipitation 50%+ or 25F or colder.",
    "Calibration Adj": "QBs only. The weekly QB formula fitted on 2021-2026 games: Base PPG counts at 0.66 (real weekly spread is narrower than season averages suggest) plus a constant, -0.8 if Questionable, -6 if he missed his team's last game and is returning. Matchup counts at 0.09 and Vegas at 0.45 per point above his team's usual implied total + 0.21 per point above the league average (shown in those columns). No expert input.",
    "Pts Over Repl": "Week projection minus a replacement-level starter at his position (the last starter in a 12-team league). Ranks the Overall tab across positions.",
    "Status": "Injury report status (from the latest report you pasted) or roster status.",
})

# Game-day weather (ffmodel.weather, Dec 6 2026): forecast per outdoor game with its source and fetch time.
# Weather Adj = tested effect (2006-2025) x Wk Proj; added to Wk Proj when weather.WEATHER_IN_PROJ (on since Dec 6 2026, Scott's rule 5 exception).
try:
    WX = weather.fetch_week(season, week, sch)
    print(f"WEATHER: fetched {len(WX)} games; sources: {sorted({r['source'] for r in WX})}")
except Exception as e:  # noqa: BLE001 - fall back to the last snapshot, never guess
    WX = weather.load_snapshot(season, week)
    print(f"WEATHER: live fetch failed ({str(e)[:80]}); {'using snapshot' if WX else 'no forecast'}")
WXT = weather.by_team(WX or [])
# Teammates out this week (ffmodel.lineup, Dec 6 2026): lead RB, top 2 WRs, top TE, starting OL and LT on this week's
# report. Lineup Out Adj = tested share x Wk Proj; added to Wk Proj (LINEUP_IN_PROJ, Scott's Dec 6 rule 5 exception).
LU, LU_SRC = lineup.team_flags(season, week) if not FUTURE else (pl.DataFrame(), "future week: no injury report yet")
LU_ROWS = {r["team"]: r for r in LU.iter_rows(named=True)} if LU.height else {}
wx_tbl = pl.DataFrame({"team": list(WXT), "wx_label": [weather.label(r) for r in WXT.values()],
                       **{f"wx_{p}": [weather.share(p, r) for r in WXT.values()] for p in weather.EFFECT}},
                      schema_overrides={f"wx_{p}": pl.Float64 for p in weather.EFFECT}) if WXT else None

out_dir = DATA / "output"
cfg = load_leagues()
_sun = max(_dt.date.fromisoformat(g) for g in games["gameday"].unique().to_list())
ecr_wk, ecr_note = expert.latest("weekly", week_sunday=_sun)
print("EXPERT:", ecr_note)
print("EXPERT FILE:", expert.save_week_snapshot(week, _sun, season))
try:  # Sleeper projections (fifth source, Dec 14 2026): saved for grading and preflight only, NOT blended into Wk Proj
    from ffmodel import sleeper as _sleeper
    print("SLEEPER FILE:", _sleeper.save_week(week, "/mnt/project-files/ff-model/inputs/expert", season))
except Exception as _e:  # noqa: BLE001
    print(f"SLEEPER FILE: not saved ({str(_e)[:80]})")
expert_notes = {}
for lg in ("burbs", "cbs"):
    col = f"pred_ppg_{lg}"
    d = ros.project(season, thru, lg)
    d = d.with_columns((pl.col(col) - pl.col("sched_adj") - pl.col("fill_adj").fill_null(0)).alias("base"))  # fill-in bump is applied in full below
    # this week's matchup
    w = pl.read_parquet(DATA / "processed" / "player_weeks.parquet").filter(pl.col("season") == season, pl.col("week") <= thru)
    eff = defense_effects(w, f"fpts_{lg}").select("position", pl.col("opponent_team").alias("opp"), pl.col(f"def_fpts_{lg}").alias("eff"))
    dw = dst_weeks().filter(pl.col("season") == season, pl.col("week") <= thru)
    mu = dw[f"fpts_{lg}"].mean()
    off = dw.group_by("opponent_team").agg(((pl.col(f"fpts_{lg}") - mu).sum() / (pl.len() + 4)).alias("eff")).rename({"opponent_team": "opp"})
    eff = pl.concat([eff, off.with_columns(pl.lit("DEF").alias("position")).select("position", "opp", "eff")])
    d = (d.join(games, on="team", how="inner").join(eff, on=["position", "opp"], how="left")
           .join(last3.select("player_id", pl.col(f"l3_{lg}").alias("l3")), on="player_id", how="left"))
    m = pl.col("position").replace_strict(MATCH, return_dtype=pl.Float64)
    v = pl.col("position").replace_strict(VEGAS, return_dtype=pl.Float64)
    impd = pl.when(pl.col("position") == "DEF").then(pl.col("opp_imp") - pl.col("avg_oimp")).otherwise(pl.col("imp") - pl.col("avg_imp"))
    news = pl.col("news").fill_null("")
    q = d.filter(pl.col("news").fill_null("").str.starts_with("Questionable"), pl.col("status") == "active")
    pc = (playchance.predict(season, week, q) if not FUTURE
          else pl.DataFrame(schema={"player_id": pl.Utf8, "p_play": pl.Float64}))
    d = d.join(pc, on="player_id", how="left")
    play = (pl.when(pl.col("status").is_in(["out_week", "out_long", "season", "dated", "gone"])).then(0.0)
              .when(pl.col("status") == "practice").then(0.05)
              .when(pl.col("status") == "no_games").then(0.15)
              .when(~pl.lit(FUTURE) & news.str.starts_with("Questionable") & pl.col("p_play").is_not_null()).then(pl.col("p_play"))
              .when(~pl.lit(FUTURE) & news.str.starts_with("Questionable") & news.str.to_lowercase().str.contains("concussion")
                    & news.str.contains("DNP|limited")).then(CONCUSSION_PLAY)
              .when(~pl.lit(FUTURE) & news.str.starts_with("Questionable") & news.str.contains("DNP")).then(DNP_PLAY)
              .when(~pl.lit(FUTURE) & news.str.starts_with("Questionable") & news.str.contains("limited")).then(LIMITED_PLAY)
              .when(~pl.lit(FUTURE) & news.str.starts_with("Questionable")).then(QUESTIONABLE_PLAY)
              .otherwise(1.0))
    d = d.with_columns((m * pl.col("eff").fill_null(0)).alias("match_adj"), (v * impd.fill_null(0)).alias("vegas_adj"),
                       play.alias("play"))
    # top WR (7+ targets a game) may sit: teammates pick up his work. 2016-2025, games the team's top WR
    # missed: other WRs scored about +2.0 pts and the top TE about +0.9 vs their usual (scratch study).
    # Scaled by the chance he sits.
    tg = (pl.read_parquet(DATA / "processed" / "player_weeks.parquet")
            .filter(pl.col("season") == season, pl.col("week") <= thru, pl.col("position") == "WR")
            .group_by("player_id").agg(pl.len().alias("g"), pl.col("targets").fill_null(0).mean().alias("tpg")))
    star = (d.join(tg, on="player_id").filter(pl.col("g") >= 3, pl.col("tpg") >= 7)
              .sort("tpg", descending=True).group_by("team").first()
              .select("team", pl.col("player_id").alias("star_id"), pl.col("player_display_name").alias("star"),
                      (1 - pl.col("play")).alias("sit")))
    d = d.join(star, on="team", how="left").with_columns(pl.col("sit").fill_null(0))
    te1 = pl.col("base").rank("ordinal", descending=True).over("team", "position") == 1
    bump = (pl.when(pl.col("player_id") == pl.col("star_id")).then(0.0)
              .when(pl.col("position") == "WR").then(2.0).when((pl.col("position") == "TE") & te1).then(0.9)
              .otherwise(0.0) * pl.col("sit"))
    # next man up: when the lead QB / RB / TE may sit, his backup gets that player's own fill-in bump (his
    # history of games the lead missed, this season and earlier, shrunk to the league average: QB +8.9,
    # RB +5.6, TE +2.0 burbs). Scaled by the chance the lead sits. Long-term absences are already in ROS PPG,
    # so only this week's injury report counts. WRs: every other WR gets his own bump (league +1.8) instead
    # of a flat +2.0 when the top WR may sit.
    fb, fpr = fillin.bumps(lg, season, thru)
    d = d.join(fb.select("player_id", pl.col("bump").alias("own_bump"), "n_ev"), on="player_id", how="left")
    d = d.with_columns(pl.col("own_bump").fill_null(pl.col("position").replace_strict(fpr, default=0.0, return_dtype=pl.Float64)),
                       pl.col("n_ev").fill_null(0))
    nm = []
    tgp = d.filter(pl.col("position") != "DEF").group_by("team").agg(pl.col("n").max().alias("team_g"))
    for p_ in ["QB", "RB", "TE"]:
        ps = d.filter(pl.col("position") == p_)
        if p_ == "QB":  # depth chart order: starter, then backups by depth rank
            ps = ps.sort([pl.col("status") == "backup", pl.col("dc_rank").fill_null(99), pl.col("base")], descending=[False, False, True])
        else:
            ps = ps.sort("base", descending=True)
        # lead_share: share of the team's games the lead has played. The stand-in's own average already holds
        # the games the lead missed, so the bump only applies to the part that is new.
        ld = (ps.group_by("team", maintain_order=True).first().filter(~pl.col("status").is_in(["out_long", "season", "gone"]))
                .join(tgp, on="team", how="left")
                .select("team", pl.col("player_id").alias("lead_id"), (1 - pl.col("play")).alias("lead_sit"),
                        pl.col("player_display_name").alias("lead_name"),
                        (pl.col("n") / pl.col("team_g").clip(1)).clip(0, 1).fill_null(1.0).alias("lead_share")))
        nx = (ps.join(ld, on="team").filter(pl.col("player_id") != pl.col("lead_id"), pl.col("play") > 0)
                .group_by("team", maintain_order=True).first().select("player_id", "lead_sit", "lead_name", "lead_share"))
        nm.append(nx)
        if p_ == "QB":  # his pass catchers / RBs feel the downgrade (ros.QB_CHANGE), scaled by the chance he sits
            qq = ros.qb_quality(season, lg)
            lowq = float(qq["q"].quantile(0.1))
            qd = (ld.join(qq, left_on="lead_id", right_on="player_id", how="left")
                    .join(ps.join(ld.select("team", "lead_id"), on="team").filter(pl.col("player_id") != pl.col("lead_id"), pl.col("play") > 0)
                            .group_by("team").first().select("team", pl.col("player_id").alias("qb2_id")), on="team", how="left")
                    .join(qq.rename({"q": "q2", "player_id": "qb2_id"}), on="qb2_id", how="left")
                    .select("team", ((pl.col("q2").fill_null(lowq) - pl.col("q").fill_null(lowq)) * pl.col("lead_sit")).alias("qb_drop")))
    nm = pl.concat(nm)
    d = d.join(qd, on="team", how="left").with_columns(
        (pl.col("position").replace_strict(ros.QB_CHANGE, default=0.0, return_dtype=pl.Float64) * pl.col("base")
         * pl.col("qb_drop").fill_null(0)).alias("qb_wk_adj"))
    d = d.join(nm, on="player_id", how="left").with_columns(pl.col("lead_sit").fill_null(0))
    # QBs: the fill-in figure is a scoring level (a backup scores about nothing otherwise), so a stand-in is
    # worth the higher of his base and his fill-in level, never the two added together.
    qb_lift = (pl.col("own_bump") - pl.col("base")).clip(0)
    rb_bump = (pl.when(pl.col("position") == "QB").then(qb_lift).otherwise(pl.col("own_bump") * pl.col("lead_share").fill_null(1.0))
               * pl.col("lead_sit")).fill_null(0)
    bump = (pl.when(pl.col("player_id") == pl.col("star_id")).then(0.0)
              .when(pl.col("position") == "WR").then(pl.col("own_bump"))
              .when((pl.col("position") == "TE") & te1).then(0.9)
              .otherwise(0.0) * pl.col("sit"))
    d = d.with_columns((bump + rb_bump + pl.col("qb_wk_adj")).alias("absence_adj"))
    # backup QB: plays only if the starter sits -> chance = starter's sit chance, scoring at his fill-in level
    bq = (pl.col("status") == "backup") & (pl.col("position") == "QB")
    d = d.with_columns(pl.when(bq).then(pl.col("lead_sit").fill_null(0.0)).otherwise(pl.col("play")).alias("play"),
                       pl.when(bq).then(qb_lift).otherwise(pl.col("absence_adj")).alias("absence_adj"))
    # QBs (not depth-chart backups): calibrated formula (QB_CAL above). match_adj / vegas_adj are restated so the columns still add up.
    tl = wks.group_by("team").agg(pl.col("week").max().alias("_tl"))
    me = wks.group_by("player_id").agg(pl.col("week").max().alias("_pl"))
    d = d.join(tl, on="team", how="left").join(me, on="player_id", how="left")
    ret = ((pl.col("n") >= 3) & (pl.col("_pl") < pl.col("_tl"))).fill_null(False).cast(pl.Float64)
    qq = news.str.starts_with("Questionable").cast(pl.Float64)
    cal = (pl.col("position") == "QB") & (pl.col("status") != "backup")
    C = QB_CAL
    d = d.with_columns(
        pl.when(cal).then(C["eff"] * pl.col("eff").fill_null(0)).otherwise(pl.col("match_adj")).alias("match_adj"),
        pl.when(cal).then(C["dimp"] * (pl.col("imp") - pl.col("avg_imp")).fill_null(0) + C["lvl"] * (pl.col("imp") - lg_imp).fill_null(0))
          .otherwise(pl.col("vegas_adj")).alias("vegas_adj"),
        pl.when(cal).then(C["c"] + (C["base"] - 1) * pl.col("base") + C["q"] * qq + C["ret"] * ret).otherwise(0.0).alias("cal_adj"),
    ).drop("_tl", "_pl")
    d = d.with_columns((pl.col("base") + pl.col("cal_adj") + pl.col("match_adj") + pl.col("vegas_adj") + pl.col("absence_adj")).clip(0).alias("raw"))
    # expert consensus split blend (ffmodel.expert): defer to consensus when the model is above it, keep the model's fades
    # Multi-expert blend (Dec 7 2026): FantasyPros + Scott's Footballguys / Yahoo / RotoBaller files for this NFL week,
    # equal weights on the model's scale; the model counts 25% only when below the expert average (ffmodel.expert.multi_blend)
    _opp_of = {t: o for t, o in d.select("team", "opp").drop_nulls().unique("team").iter_rows()}
    _files, _fnotes = expert.load_week_files(week, lg, _opp_of, season)
    if ecr_wk is not None and "fp" in _files:  # the Friday ECR feed wins over a pasted FantasyPros page
        _files.pop("fp"); _fnotes.append("pasted FantasyPros page ignored (ECR feed has this week)")
    d, _mnote = expert.multi_blend(d.with_columns(pl.col("raw").alias("pre_expert")), "raw", ecr_wk, _files,
                                   eligible=(pl.col("play") >= 0.85) & (pl.col("status") != "backup"))
    print(f"EXPERT BLEND {lg}: {_mnote}; files: {'; '.join(_fnotes) or 'none for this week'}")
    expert_notes[lg] = _mnote
    # Consensus / Edge are per game before play chance; shown for every QB/RB/WR/TE with a consensus rank
    d = d.with_columns((pl.col("raw") - pl.col("pre_expert")).alias("expert_adj"), (pl.col("raw") * pl.col("play")).alias("wk"))
    if wx_tbl is not None:
        wshare = pl.lit(None, dtype=pl.Float64)
        for p_ in weather.EFFECT:
            wshare = pl.when(pl.col("position") == p_).then(pl.col(f"wx_{p_}")).otherwise(wshare)
        d = (d.join(wx_tbl, on="team", how="left")
               .with_columns(pl.when(pl.col("position") == "DEF").then(0.0).otherwise(wshare * pl.col("wk")).alias("wx_adj")))
    else:
        d = d.with_columns(pl.lit("no forecast").alias("wx_label"), pl.lit(None, dtype=pl.Float64).alias("wx_adj"))
    if weather.WEATHER_IN_PROJ:
        d = d.with_columns((pl.col("wk") + pl.col("wx_adj").fill_null(0)).alias("wk"))
    _lu = pl.DataFrame([(pid, LU_ROWS.get(tm, {}).get("lineup_out", ""),
                         lineup.share(ps, LU_ROWS.get(tm, {}), lineup._norm(nm)))
                        for pid, tm, ps, nm in d.select("player_id", "team", "position", "player_display_name").iter_rows()],
                       schema={"player_id": pl.Utf8, "lu_txt": pl.Utf8, "lu_share": pl.Float64}, orient="row").unique("player_id")
    d = d.join(_lu, on="player_id", how="left").with_columns((pl.col("lu_share").fill_null(0) * pl.col("wk")).alias("lu_adj"))
    if lineup.LINEUP_IN_PROJ:
        d = d.with_columns((pl.col("wk") + pl.col("lu_adj")).alias("wk"))
    # replacement = last starter in the league (flex filled by the best leftover RB/WR/TE)
    L = cfg[lg]
    n, ros_ = L["teams"], L["roster"]
    starters = {p: n * ros_.get(p, 0) for p in POS}
    rank = d.sort("wk", descending=True).with_columns(pl.int_range(1, pl.len() + 1).over("position").alias("pr"))
    left = rank.filter(pl.col("position").is_in(L["flex_eligible"]),
                       pl.col("pr") > pl.col("position").replace_strict(starters, return_dtype=pl.Int64)).head(n * ros_.get("FLEX", 0))
    for p in L["flex_eligible"]:
        starters[p] += left.filter(pl.col("position") == p).height
    repl = {p: (d.filter(pl.col("position") == p).sort("wk", descending=True)["wk"].to_list() + [0.0] * 999)[starters[p] - 1] for p in POS}
    d = d.with_columns((pl.col("wk") - pl.col("position").replace_strict(repl, return_dtype=pl.Float64)).alias("por"))
    parts = []
    for p in POS:
        s = d.filter(pl.col("position") == p).sort("wk", descending=True)
        parts.append(s.with_columns(pl.int_range(1, pl.len() + 1).alias("pos_rank"),
                                    pl.Series("tier", _tiers(s["wk"], *TIER_SHAPE[p]))))
    b = pl.concat(parts).sort("por", descending=True).with_columns(pl.int_range(1, pl.len() + 1).alias("rk"))
    b = b.join(ros.role_flags(season, thru), on="player_id", how="left").with_columns(
        pl.when(pl.col("position") == "DEF").then(pl.col("team").replace_strict(TEAMS, default=pl.col("player_display_name")))
          .otherwise(pl.col("player_display_name")).alias("player_display_name"))
    r1 = lambda c: pl.col(c).round(1)
    df = b.select(
        pl.col("rk").alias("Overall Rk"), pl.col("position").alias("Pos"), pl.col("pos_rank").alias("Pos Rk"),
        pl.col("tier").alias("Pos Tier"), pl.col("player_display_name").alias("Player"), pl.col("team").alias("Team"),
        pl.when(pl.col("home")).then(pl.col("opp")).otherwise(pl.concat_str([pl.lit("@"), pl.col("opp")])).alias("Opp"),
        pl.concat_str([pl.col("gameday").str.slice(5), pl.lit(" "), pl.col("gametime")]).alias("Kickoff"),
        r1("wk").alias("Wk Proj"),
        pl.when(pl.col("status") == "season").then(pl.lit("Out for season"))
          .when(pl.col("news").fill_null("") != "").then(pl.col("news").str.split(",").list.first())
          .when(pl.col("status") == "practice").then(pl.lit("Practice squad"))
          .when(pl.col("status") == "backup").then(pl.lit("Backup QB (depth chart)"))
          .when(pl.col("status") == "no_games").then(pl.lit("No games yet"))
          .when(pl.col("status") == "out_long").then(pl.lit("IR / PUP / suspended"))
          .when(pl.col("status") == "out_week").then(pl.lit("Out"))
          .otherwise(pl.lit("")).alias("Status"),
        (pl.col("play") * 100).round(0).cast(pl.Int32).alias("Play Chance"),
        pl.col("wx_adj").round(2).alias("Weather Adj"), pl.col("wx_label").fill_null("no forecast").alias("Weather"),
        r1("base").alias("Base PPG"), pl.col("match_adj").round(2).alias("Matchup Adj"),
        pl.when(pl.col("position") == "DEF").then(pl.col("opp_imp")).otherwise(pl.col("imp")).round(1).alias("Team Implied Pts"),
        pl.col("vegas_adj").round(2).alias("Vegas Adj"),
        pl.col("line_label").fill_null("no line").alias("Line"),
        pl.when(pl.col("position") == "DEF").then(None).otherwise(pl.col("line_move")).round(1).alias("Implied Move"),
        pl.col("cal_adj").round(2).alias("Calibration Adj"),
        pl.col("absence_adj").round(2).alias("Teammate Out Adj"),
        pl.col("lu_adj").round(2).alias("Lineup Out Adj"), pl.col("lu_txt").fill_null("").alias("Lineup Out"),
        pl.col("expert_adj").round(2).alias("Expert Adj"),
        *expert.edge_cols("pre_expert"),
        pl.col("n_experts").alias("Experts"),
        *[pl.col(f"pts_{k}").round(1).alias(f"{v} (model scale)") for k, v in expert.SOURCE_LABEL.items()],
        pl.col("role_flag").fill_null("").alias("Role"),
        r1(f"ppg_{lg}_sofar").alias("PPG So Far"), r1("l3").alias("Last 3 PPG"), pl.col("n").alias("Games Played"),
        r1("por").alias("Pts Over Repl"), pl.col("news").fill_null("").alias("Injury News"),
        pl.concat_str([pl.when(pl.col("rookie")).then(pl.lit("Rookie. ")).otherwise(pl.lit("")), pl.col("depth_note").fill_null("")]).str.strip_chars(". ").alias("Note"),
        pl.col("player_id").alias("nflverse ID"))
    # Scott's players (Gin and Jews): latest pasted rosters for this league (+ Burbs ledger moves), marked and highlighted
    import glob as _glob, pandas as _pd
    _rf = sorted(_glob.glob(str(DATA / "input" / f"{lg}_rosters_2026wk*.csv")), key=lambda f: int(f.split("wk")[-1].split(".")[0]))
    mine = {}
    if _rf:
        _r = _pd.read_csv(_rf[-1]).fillna("")
        if lg == "burbs":
            from ffmodel import ledger
            _r = ledger.apply(_r)
        mine = dict(_r[_r.Team == "Gin and Jews"][["Player", "Slot"]].values)
    _nm = lambda x: "".join(ch for ch in str(x).lower() if ch.isalpha()).replace("iii", "").replace("jr", "")
    _mk = {_nm(k): v for k, v in mine.items()}
    df = df.with_columns(pl.col("Player").map_elements(lambda x: _mk.get(_nm(x), ""), return_dtype=pl.Utf8).alias("My Team"))
    from ffmodel.qbctx import qb_context
    df = df.join(qb_context(season, thru, f"fpts_{lg}"), on="nflverse ID", how="left")
    _cols = [c for c in df.columns if c not in ("QB Context", "nflverse ID", "My Team")]
    _cols.insert(_cols.index("Player") + 1, "My Team")
    df = df.select(_cols + ["QB Context", "nflverse ID"])
    # keep the sheets readable: players who could plausibly start
    df = df.filter((pl.col("Wk Proj") >= 1.0) | (pl.col("Pos Rk") <= 40) | (pl.col("My Team") != ""))  # always show Scott's players
    wb = Workbook()

    def sheet(ws, frame, freeze):
        ws.append(frame.columns)
        for c in ws[1]:
            c.font, c.fill = Font(bold=True, color="FFFFFF"), PatternFill("solid", fgColor="1F3864")
        mi = frame.columns.index("My Team") if "My Team" in frame.columns else None
        hl = PatternFill("solid", fgColor="FFF2A8")
        for row in frame.iter_rows():
            ws.append(list(row))
            if mi is not None and row[mi]:
                for c in ws[ws.max_row]:
                    c.fill = hl
                    c.font = Font(bold=True)
        ws.freeze_panes = freeze
        for c in ws.columns:
            ws.column_dimensions[c[0].column_letter].width = max(9, min(26, max(len(str(x.value or "")) for x in c[:60]) + 2))

    ws = wb.active
    ws.title = "Overall"
    sheet(ws, df, "F2")
    for p in POS:
        sub = df.filter(pl.col("Pos") == p).sort("Pos Rk").drop("Pos")
        sheet(wb.create_sheet(p), sub.select(["Pos Rk"] + [c for c in sub.columns if c != "Pos Rk"]), "D2")
    fx = df.filter(pl.col("Pos").is_in(L["flex_eligible"])).sort("Wk Proj", descending=True).with_columns(
        pl.int_range(1, pl.len() + 1).alias("Flex Rk"))
    sheet(wb.create_sheet("FLEX"), fx.select(["Flex Rk"] + [c for c in fx.columns if c not in ("Flex Rk", "Overall Rk", "Pos Tier")]), "E2")
    ws = wb.create_sheet("Notes")
    for line in [
        f"{'THE BURBS' if lg == 'burbs' else 'CBS'}: week {week} rankings, {season}, using games through week {thru}.",
        f"On bye: {', '.join(byes) if byes else 'none'}.",
        "Wk Proj = (Base PPG (rest-of-season talent/role, schedule removed) + Matchup Adj + Vegas Adj + Teammate Out Adj + Expert Adj) x Play Chance, + Weather Adj + Lineup Out Adj.",
        "Matchup: this opponent's points allowed to the position this season vs what those players usually score.",
        "Vegas: team implied points this week vs its usual this season. Weights fitted on 2021-2025 weeks 5-17:",
        "  matchup x1.0 QB, x0.45 RB, x0.35 WR, x0.55 TE, x0.5 DEF; Vegas +0.075/pt RB and TE, +0.13/pt K, -0.25/pt of opponent's total for DEF.",
        "  Honest caveat: matchups and lines explain only a small part of one week's score (week-to-week noise is large);",
        "  they mattered most for defenses. Use them as tiebreakers between similar players, not to bench a stud.",
        "Teammate out: if a team's top WR may sit, other WRs get up to +2.0 and the top TE +0.9 (history 2016-2025), scaled by the chance he sits.",
        "Next man up: when a starting QB / RB / TE or the top WR may sit, his backups get their own historical fill-in bump (see Teammate Out Adj).",
        f"Lineup Out: his team's lead RB / top 2 WRs / top TE / starting OL and LT on this week's report ({LU_SRC}).",
        "  Lineup Out Adj (tested 2006-2025 beyond the betting line): WRs +7.9% if the WR2 sits, +3.6% if the TE1 sits, -5.7% if 2+ OL starters sit,",
        "  -4.3% if the LT sits; RBs -5.5% if 2+ OL starters sit; QBs and TEs none. " + ("Included in Wk Proj." if lineup.LINEUP_IN_PROJ else
        "NOT in Wk Proj (under the rule 5 2% bar; shown for start/sit tiebreaks)."),
        "Injuries: the NFL's official report plus news notes. Out / Doubtful / IR = 0. Questionable = fitted chance to play from 7,628 listed players",
        "  2009-2025: last practice, body part, position, games missed in the last 8 weeks and team record (tested Dec 1 2026: 7% more accurate than",
        "  the flat 75% full / 65% limited / 45% no practice rates, which kickers still use).",
        "Overall tab is ranked by points over the last starter at the position in a 12-team league (for trades of value across positions,",
        "  use the ROS file instead). FLEX tab ranks RB/WR/TE together by Wk Proj.",
        f"Rerun: PYTHONPATH=src python3 scripts/build_weekly.py {season} {week}",
    ]:
        ws.append([line])
    ws.column_dimensions["A"].width = 120
    path = out_dir / f"weekly_{season}_wk{week}_{lg}.xlsx"
    wb.save(path)
    add_guide(path)
    fr = freshness.checks(season, week)
    freshness.add_sheet(path, fr)
    # snapshot for the accuracy scorecard (scripts/scorecard.py); frozen once Sunday's games have kicked off
    # expert_adj is per game before play chance: model-only projection = proj - expert_adj x play/100
    import datetime as _dt
    snap = DATA / "tracking" / f"weekly_{season}_wk{week}_{lg}.csv"
    snap.parent.mkdir(exist_ok=True)
    sundays = [g for g in games["gameday"].unique().to_list() if _dt.date.fromisoformat(g).weekday() == 6]
    lock = _dt.datetime.fromisoformat((min(sundays) if sundays else games["gameday"].min()) + "T17:30:00+00:00")
    if not snap.exists() or _dt.datetime.now(_dt.timezone.utc) < lock:
        df.select([pl.col(k).alias(v) for k, v in {"Pos": "pos", "Player": "player", "Team": "team", "Wk Proj": "proj",
                   "Status": "status", "Play Chance": "play", "Base PPG": "base", "PPG So Far": "sofar", "Last 3 PPG": "last3",
                   "Matchup Adj": "match", "Vegas Adj": "vegas", "Calibration Adj": "cal", "Teammate Out Adj": "mate", "Injury News": "news",
                   "Expert Adj": "expert_adj", "Consensus": "consensus", "Experts": "n_experts",
                   **{f"{v} (model scale)": k for k, v in expert.SOURCE_LABEL.items()}, "nflverse ID": "player_id"}.items()]).write_csv(snap)
    print(path, df.height, "byes:", byes)
    print("DATA CHECK:", freshness.summary(fr))
state.log("build_weekly", week, outputs=[out_dir / f"weekly_{season}_wk{week}_{lg}.xlsx" for lg in ("burbs", "cbs")],
          note=f"{ecr_note}; {expert_notes.get('burbs', '')}; weather {'in' if weather.WEATHER_IN_PROJ else 'not in'} Wk Proj")

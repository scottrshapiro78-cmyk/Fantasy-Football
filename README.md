# Fantasy Football 2027 ranking model

Projects every player's 2027 stat line from his full NFL history, adjusts it for opponents,
team context (QB, play-caller, offense) and expected games played, then scores it under each
league's rules and ranks players by value over a simulated replacement level. Rankings feed the
Draft Optimizer in the auction workbook.

**Start here (every session):** read `/mnt/project-files/ff-model/STATE.md`. It lists what is already built and saved
(per NFL week), the branch to use, active workarounds and the last runs, so nothing is redone (`docs/rules.md` rule 17).
Decision answers then follow `docs/decision_workflow.md`. `scripts/state.py` shows and updates the state.

Leagues (settings in `config/leagues.yaml`):

| League | Draft | Starters | Scoring |
| --- | --- | --- | --- |
| The Burbs | $200 auction | QB, 2 RB, 3 WR, TE, FLEX, K, DEF | Full PPR, 4-pt pass TD, -2 INT, return yards |
| CBS 2026-2027 | Snake | QB, 2 RB, 2 WR, TE, FLEX, K, DEF | Full PPR, 6-pt pass TD, -1 INT |

## Status

Status (31 Oct 2026): all phases built. Boards: `scripts/build_boards.py`; 2026 look-back: `scripts/lookback_2026.py`. Rerun both in January on the final 2026 season. Findings: docs/findings.md.

## Run

```
pip install -r requirements.txt
PYTHONPATH=src python3 scripts/build_history.py   # downloads 2012-2026, scores both leagues
python3 -m pytest -q                                # scorer reproduces nflverse PPR exactly
```

Data is cached in `data/` (git-ignored).

## Check before sending advice: game timing and injury tags (rule 11, Nov 19 2026)

Every game day, opponent or bye named in advice must come from the nflverse schedule for the week it is about, never
from pasted text of another week, and Questionable/Doubtful tags must come from this week's report. Exit 1 = do not
send the advice until it is fixed.

```
PYTHONPATH=src python3 scripts/check_schedule.py facts "Kenneth Walker III,Chris Olave"  # write advice from this
PYTHONPATH=src python3 scripts/check_schedule.py text advice.md                         # check the draft
PYTHONPATH=src python3 scripts/check_schedule.py tags                                   # stale tags, both leagues
PYTHONPATH=src python3 scripts/check_schedule.py notes [--fix]                          # notes vs. newer reports
```

`notes` compares every manual note in `data/input/news_2026.tsv` with the live ESPN feed and this week's official
NFL injury report. A note is flagged when a newer source disagrees (a Scott note only wins while it is dated later
than the feed entry), when the note's return date is before the current week, or when the player is practicing
while the note says Doubtful/Out/IR. `--fix` rewrites the notes a newer source settles and removes players the feed
now lists as healthy; it leaves for a person a Scott note with no date, a practice-report conflict, and an expired
note for a player not on the feed (PUP/NFI players are often missing from it). Conflicts on players rostered in
either league block advice (exit 1); the rest are listed. Run it on every refresh, before build_ros.py.

The text check ties each day ("tonight", "Thursday"), opponent ("at Buffalo", "BUF") or "bye" to the player or team
named in the same sentence, honours "next week", "week N" and "Thanksgiving", and reads "doesn't play" as a negative
claim. It cannot resolve pronouns ("his Thursday game"), so name the player. Tests: `tests/test_schedule_check.py`.

## Live betting lines (Dec 6 2026)

`src/ffmodel/lines.py` pulls this week's spread and over/under for every game from ESPN's public scoreboard feed
(`site.api.espn.com/.../nfl/scoreboard?seasontype=2&week=N&dates=2026`, no key; the line is ESPN's sportsbook partner,
DraftKings in 2026, current plus opening line). Before this, implied totals came only from the nflverse schedule, as of
the moment the weekly file was built. Per game it uses, in order: the live ESPN line, the last logged pre-game line (ESPN
drops odds once a game is final), then the nflverse schedule line, and says which with the fetch time. Nothing is guessed.

- Every fetch writes `data/input/lines_<season>_wk<N>.csv`; every line that changed since the last fetch is appended to
  `data/tracking/lines_log_<season>.csv` (time, old and new spread/total, implied-points move): the line-move log.
- `scripts/build_weekly.py` uses the live lines for Team Implied Pts and Vegas Adj (and the QB formula), and adds
  **Line** (spread from his team's side, total, opening line, [source, fetch time]) and **Implied Move** (implied points
  now minus at the open). The Data Check tab has a Betting lines row.
- `scripts/check_rules.py preflight` prints a LINE per player and his team's implied total now vs in the weekly file;
  a move of 1.5+ points goes in SAY IN REPLY.
- Game day: `PYTHONPATH=src python3 scripts/refresh_lines.py [week] [--rebuild]` fetches, lists every team's move since
  the weekly build (Scott's teams starred) and, with `--rebuild`, reruns build_weekly when anything moved 1.5+. The
  Sunday inactives run rebuilds the weekly file, so it picks up the latest lines on its own.
- Player props are not in the free feed (The Odds API paid plan would be the next step). Tests: `tests/test_lines.py`.

## Game-day weather (Dec 6 2026)

`src/ffmodel/weather.py` fetches the forecast for every game of the week (ESPN game summary / AccuWeather: conditions,
temperature, gusts, chance of precipitation; Open-Meteo for sustained wind where the network allows it; manual entries in
`data/input/weather_manual_2026.csv` with source and time win). Each run saves `data/input/weather_<season>_wk<N>.csv`
with the fetch time. Nothing is filled in by guess: a missing forecast shows as "no forecast" / blank.

- `scripts/build_weekly.py` adds two columns: **Weather** (forecast, [source, fetch time], notes) and **Weather Adj**
  (points, already included in Wk Proj). The 2006-2025 test (`scripts/study_weather.py`, docs/technique_backlog.md)
  found real effects (wind 15+ mph QB -8%, WR -7%, TE -7%, K -9%; rain/snow QB -6%, WR -4%, TE -12%, K -8%; RB none) but
  the weekly miss drops under the 2% rule 5 bar; Scott chose on Dec 6 2026 to fold it in anyway
  (`weather.WEATHER_IN_PROJ = True`; set False to show it as a separate column only).
- `scripts/check_rules.py preflight` prints a WEATHER line per player, puts BAD WEATHER in SAY IN REPLY, and warns when
  gusts are 15+ but no source gives the sustained wind (check a forecast and add it to the manual file).
- Backtest data: `FF_DATA=data_2006 FF_FIRST_SEASON=2006 PYTHONPATH=src python3 scripts/fetch_pbp_weather.py`, then
  `scripts/study_weather.py` with the same variables.

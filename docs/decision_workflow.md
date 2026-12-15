# Decision workflow (living document)

Every lineup, start/sit, waiver, stash, trade, streaming, playoff-odds or draft answer follows this file. It is the long
form of the project instructions and of rule 15 in `docs/rules.md`; if they ever differ, the project instructions win
and this file gets fixed. Scott should never have to walk us through these steps.

**Two rules above all others**
1. Never make up a number or a result. If a number is missing, stale or ambiguous, say so and ask Scott for it.
2. When something is unclear (which league, which week, which player, what he means), ask one short question,
   but do every step below that does not depend on the answer first.

How it is enforced
- `PYTHONPATH=src python3 scripts/check_rules.py preflight <cbs|burbs> "Player A,Player B"` runs the data half of
  step 0 (sources and their dates, slate match, model build date, roster file date, byes, kickoffs, stacking,
  who is ahead of each player). Every "SAY IN REPLY" line goes in the answer. A BLOCKER means stop and ask.
- The web half of step 0 (injury news and official statuses) cannot be scripted from here: do it every time.
- The audit at the end of this file grades any answer against these steps.
- Each time Scott has to correct us, add a row to the corrections log at the bottom in the same turn, and add or
  sharpen the step that would have caught it.

---

## Step 0: before any answer (all categories)

Do these in order. Each one is a correction Scott has had to make.

| # | Step | How |
|---|---|---|
| 0.0 | **Read `/mnt/project-files/ff-model/STATE.md` first and reuse what is saved.** It lists, per NFL week, the expert files saved, the model files built (and whether FantasyPros and weather are in them), unfiled uploads, the last runs and the workarounds. | Don't re-pull a saved source or rebuild a fresh output; rerun only if an input changed. Log anything you run or save (`scripts/state.py log`, `file-upload`). Preflight prints the same "Already done" lines. |
| 0.1 | **Save every paste first, then identify the league and treat Scott's paste as the truth.** Before answering, write any pasted roster, lineup, standings or free-agent list to a file (rosters -> `<league>_rosters_2026wk<N>.csv`, his team from the paste and other teams from the last file, with a Source column; standings -> `inputs/<league>_standings_2026wk<N>.csv`; free agents -> `free_agents_<league>_2026wk<N>.csv`; expert files -> `inputs/expert/`) and log it (`scripts/state.py log roster_paste ...`). A paste that only lives in chat is lost to the next session (Dec 7: both rosters pasted Dec 6 were never saved). A pasted roster, lineup or free-agent list is his league's current data. Both leagues are hosted on Yahoo: a Yahoo footer does not mean "another league". | Paste beats every file. Pick pickups only from the pasted free-agent list. If the league is unclear, ask, but keep working. |
| 0.2 | **Rebuild his roster as of now.** Paste first, then `<league>_rosters_2026wk<N>.csv` + `burbs_my_moves.csv` + the confirmed rows of `decisions/moves_2026.csv` (the ledger applies them). A row there with status `unknown` (a bid or trade whose result was never told to us) means ask Scott before using that player. A player is "available" only if the paste or a same-day roster says so. | Preflight prints the roster file date. Over 2 days old and no paste: say so and ask for the roster. |
| 0.3 | **Load the newest expert files and check that each covers this week's games.** FantasyPros, Yahoo, Footballguys, RotoBaller (`inputs/expert/`, plus any unfiled upload in `uploads/hearth/`), and the model's weekly and ROS files. | Preflight shows each file, its date, its age (flag > 2 days) and whether its opponents match this week's schedule. Match on opponents, never on the week label (Scott's league calls a week by its own number). |
| 0.4 | **Web check of injuries and game statuses, and game-day weather, now.** For every player in the answer, his QB, and the starter ahead of him: official status (Out / Doubtful / Questionable), practice report, and news since the model was built. For every outdoor game in the answer: the weather forecast (wind, rain/snow, cold). | Quote the source and its time. Friday's final report beats Wednesday's. A file status is never enough on its own. Weather: preflight prints a WEATHER line per player (ESPN/AccuWeather or Open-Meteo, fetch time, Weather Adj in points) and puts BAD WEATHER in SAY IN REPLY. Put it in the per-source table. Betting line: preflight prints a LINE per player (spread, total, opening line, ESPN/DraftKings, fetch time) and the move in his team's implied total since the weekly file was built; a move of 1.5+ goes in SAY IN REPLY: run `scripts/refresh_lines.py --rebuild` before quoting Wk Proj. If it says the sustained wind is unknown with gusts 15+, or the forecast is over 12 hours old, check a current forecast on the web and add it to `data/input/weather_manual_2026.csv` (source, time). Weather Adj is in Wk Proj (Scott's Dec 6 rule 5 exception); if the forecast changed since the build, adjust by the preflight figure. |
| 0.5 | **Check what has already played or locked.** Thursday/Friday/Saturday games, a player's kickoff vs now, bye weeks this week and next. | Preflight marks "ALREADY PLAYED/LOCKED" and bye weeks. |
| 0.6 | **Compare like with like.** Scoring differs (Burbs and CBS settings, standard vs PPR vs half-PPR, Yahoo vs Rotowire projections on the league page). Show a small table, one column per source, and compare players within a source, never a model number against an expert number. | If a source is on another scale, say which, and use its rank or its gap between the two players instead. |
| 0.7 | **Count roster concentration and contingency.** Same-team stacking (preflight lists it), shared bye weeks, and who gains if a starter ahead of a player gets hurt. | Preflight lists "STACK" and "ahead of him". |
| 0.8 | **Give one recommendation**, the reason in a sentence or two, the per-source table, each source's date, and the conditions that would flip it. | See "Reply format". |

---

## Category workflows (step 0 always comes first)

### Start/sit
1. Lineup slots and lock times: who is still unlocked, and whether a late player has a later-kickoff backup
   (a bench player whose game started can't replace a late scratch).
2. Per-source table for the players in question (model, FantasyPros, Yahoo, Footballguys, RotoBaller if this slate).
3. Play chance: official status + practice (Q+DNP 44%, Q+Limited 75%, Q+Full 88%; answers.md). Concussion and
   hamstring are lower.
4. Football factors (below): Vegas implied total and spread, weather for outdoor games, QB status, injured teammates.
5. Floor vs ceiling: say which one the matchup needs if Scott gives the matchup or his win odds.

### Waivers and stashes

**Add/drop guard (Dec 12 2026, after the declined CBS Sampson-for-Lemon call).** Before suggesting any add/drop, run
`PYTHONPATH=src python3 scripts/check_rules.py waiver <burbs|cbs> <week> "Add" "Drop"` (rules in src/ffmodel/waivers.py).
It refuses a move that (1) drops the last backup at QB/RB/WR (starters + 1 kept; RB+WR+TE keep starters + FLEX + 1),
(2) adds a player who would not start this week and doesn't beat the dropped player's rest-of-season PPG,
(3) adds a one-week rental (ROS under 75% of this week) who would not start, or (4) drops a keep position
(data/input/waiver_keep.json: Scott's backup QB and RBs). Any problem = say "no move". Name the dropped player's role
(only backup WR, handcuff) in the answer.
1. Free-agent pool = Scott's paste. Confirm every name in the answer is on it.
2. Need: open slots, byes in the next 2 weeks and the playoff weeks, injuries on his roster, positions he can't fill.
3. Two values: this week (only if the player is still unlocked) and rest of season / playoff weeks (15-17).
4. Upside stash: who gains if the starter ahead of him is hurt. Name that starter, his status and history.
5. Concentration: don't add a fifth player from one offense without saying why.
6. Bids: from the pipeline value only (rule 8); show budget left and competing budgets.
7. Run `check_rules.py plan` before any add/drop (rule 7).
8. **Log it** (Dec 7 2026): every recommended add, drop, FAAB bid and IR move gets a row in `ff-model/decisions/moves_2026.csv`
   (status `recommended`). When Scott says what he did, change it to `confirmed` (with the bid he placed) or `declined`.
   After waivers clear, if the result is still not on file, set `unknown` and ask Scott in the next answer.

### Trades
**The 2026 trade deadline passed on Nov 28 in both leagues** (`inputs/league_settings_2026.md`). Answer trade questions
for 2026 with that fact; the steps below apply again from the 2027 season.

1. Keep-list (rule 1), no injured players offered (rule 2), `trade_finder.py` numbers only (rule 8).
2. Value both this week to 14 and playoff weeks 15-17, plus playoff and title odds from `playoff_sim.py`.
3. **An offer the other manager proposed is real: acceptance is ~100%.** Compare it with "no trade", not with an
   ideal counter. A counter or a bigger ask is worth it only if gain x chance of acceptance beats the deal on the table,
   and the risk of losing the deal is said out loud. The model's "they lose X" is irrelevant once they have offered.
4. Small model gains (1-2 pts/wk) are inside the projection error: say so, and lean on role, opportunity and
   the playoff schedule, not on the point estimate alone.
5. Byes: an incoming player's bye in weeks 12-14 costs regular-season points; his playoff-week schedule matters more.
6. Shutdown risk: team out of contention, nagging injury, rookie (answers.md: nagged + dead team 18% of games missed).
7. Partner: eliminated teams first; don't strengthen a playoff rival or an upcoming opponent.
8. Before answering "should I accept", give a yes/no in the first line.
9. **Log it** (Dec 7 2026): each offer we recommend or Scott receives gets `trade_in` / `trade_out` rows in
   `ff-model/decisions/moves_2026.csv` (partner, status `recommended`); update to `confirmed` / `declined` when Scott says.

### QB, K and DEF streaming
1. QB: Vegas implied team total and spread (adopted Nov 26, QB_CAL), opponent pass defense only lightly (Vegas already
   prices it), the QB's status and his receivers' statuses, weather, Thursday/short week.
2. K: scoring chances (drives to the 30, red-zone stalls), indoor/home, unsettled-kicker teams (answers.md, Nov 18).
3. DEF: opponent implied total, opponent QB (backup or rookie), turnovers and sacks allowed, weather.
4. Never drop his only K, DEF, QB or TE without a replacement in the same move (rule 4).

### Playoff odds
1. Standings and schedule on file first (rule 10); playoff_sim.py only.
2. State the date of the standings and injuries used; rerun only when they changed.
3. Give the odds with and without this week's win, and for any move being weighed.

### Draft prep (2027)
1. Projections from the model's preseason build, with the 2027 expert blend refit (rule 11).
2. League settings for each league (auction vs snake, scoring, roster), keepers if any.
3. Injury risk, team changes, QB changes, age curves; everything adopted through rule 5 only.

### Player-fact questions ("how has X played", "who is his QB")
1. `check_rules.py facts "<player>"` before writing any stat (rule 12).
2. `docs/answers.md` first (rule 13).

---

## Record every decision (all categories, Dec 7 2026)

A fact or decision that lives only in a chat is lost to the next session. Before ending a turn that produced one, write it down:

| What | File | Who reads it |
|---|---|---|
| Final start/sit per slot | `decisions/lineups_2026.csv` (start/sit step 6) | grading, "what did I start" |
| Adds, drops, FAAB bids, IR moves, trade offers and their outcomes | `decisions/moves_2026.csv` | ledger (check_rules plan, trade_finder, playoff_sim), step 0.2 |
| Scott's approvals of rules, model changes and exceptions to the 2% rule, with the PR and whether it is in main | `decisions/approvals_2026.csv` (and rules.md) | every session before saying a feature is live |
| Pasted rosters, standings, free agents | `<league>_rosters_2026wk<N>.csv`, `inputs/<league>_standings_2026wk<N>.csv` | step 0.2, playoff_sim |
| Anything we still need from Scott | STATE.md "Open questions for Scott" | every session (ask at the next chance) |

- Never cite "said in chat" as the source of a fact: file it, then cite the file.
- A model number quoted in a decision must be in a file in this folder. The run log flags builds that were
  `NOT COPIED to project folder`; copy them (or rerun with `--copy-to`) before quoting them.
- A feature counts as live only once its PR is merged into main (`gh api repos/scottrshapiro78-cmyk/fantasy-football/pulls?state=open`);
  until then say "approved, not merged" and use the main-branch numbers.

---

## Football factors to check (each answer, as they apply)

| Factor | Where | Use |
|---|---|---|
| Vegas implied total and spread | weekly file (Team Implied Pts, Vegas Adj, Line, Implied Move), preflight LINE line (live ESPN/DraftKings, fetch time), `scripts/refresh_lines.py` on game day | game script: trailing teams pass more, leading teams run |
| Weather (wind 15+ mph, rain/snow, cold) | preflight WEATHER line, weekly file Weather / Weather Adj, web if wind unknown | 2006-2025 effect beyond the betting line: wind 15+ QB -8%, WR -7%, TE -7%, K -9%; rain/snow QB -6%, WR -4%, TE -12%, K -8%; RBs none; cold alone none. In Wk Proj since Dec 6 (src/ffmodel/weather.py) |
| QB status / QB change | weekly file QB Context, web | a backup QB drags his receivers (Andrews 11.0 vs 4.0 PPG) |
| Injured teammates | Teammate Out Adj, web | breakouts during teammates' absences fade when they return (Lemon, Nov 19) |
| Starting OL / LT, RB1, top WRs, TE1 out | preflight LINEUP line, weekly file Lineup Out / Lineup Out Adj, web (official report lists linemen) | 2006-2025 effect beyond the betting line: QB none (RB1 / WR1 / WR2 / TE1 / OL / LT all |t| < 2 or wrong sign); WR +7.9% if WR2 out, +3.6% if TE1 out, -5.7% if 2+ OL starters out, -4.3% if LT out; RB -5.5% if 2+ OL out. In Wk Proj since Dec 6 (Scott's rule 5 exception); if the report changed since the build, adjust by the preflight figure. Check that the "LT" really is the left tackle: preflight names him from depth charts |
| Snap share and work share trends | Role column, weekly file | small effect (TE snaps ~2%); say it is a weak signal |
| Starter ahead hurt (contingency) | preflight "ahead of him", web | upside stash value |
| Short week, travel, Thursday/Friday games | schedule | lock times; Thursday players lock before Friday reports |
| Late-season shutdowns | standings, injury tag, rookie | weeks 14-17, eliminated teams; nagged stars on dead teams miss more |
| Byes (this week, next week, playoff weeks) | preflight | starting slots must stay filled (rule 7) |

---

## Reply format

1. First line: the pick or the yes/no.
2. One or two sentences of why.
3. A small table: one row per player, one column per source, each source's date in the header; a source on
   another scale is labeled.
4. "Stale or missing:" every SAY IN REPLY line from preflight.
5. "This flips if:" one or two conditions (a status change, a different scoring view).

---

## Auditing an answer

Score each step for the answer: Done, Missed or Not needed. Any Missed step in 0.1-0.7 is a failed answer.

| Step | Question to ask of the answer |
|---|---|
| 0.1 | Did it use Scott's paste as the truth and only his free-agent list? |
| 0.2 | Is every player it calls "available" or "yours" right as of today? |
| 0.3 | Does it name each source with its date, and did each source cover this week's games? |
| 0.4 | Did it check injuries and statuses on the web today and quote the source? Did it give the weather (with source and time) for every outdoor game in the answer? |
| 0.5 | Did it skip players already played/locked or on bye? |
| 0.6 | Does every comparison stay within one scale? |
| 0.7 | Did it count stacking and contingency? |
| 0.8 | One recommendation, reason, table, flip conditions? |

Audit cadence: the Tuesday refresh audits the decision answers from the last week (threads with start/sit, waiver
or trade answers) against this table and adds any miss to the log below.

---

## Corrections log

Newest first. One row per correction Scott had to make. "Step" is the workflow step that now covers it.

| Date | What went wrong | What Scott had to tell us | Step | Fix |
|---|---|---|---|---|
| Dec 12 | Suggested CBS add Sampson / drop Lemon: Lemon was the only backup WR and Sampson would not start (one-week rental) | "if i drop lemon who are my back up wr ... why suggest?" | waivers (guard) | `check_rules.py waiver`: depth, must-start-or-beat-ROS, rental flag, keep positions |
| Dec 12 | Called Meyers a possible Burbs free agent because a page-by-page paste skipped him | "i own meyers and am starting him in burbs" | 0.2 (roster memory) | my_rosters_current.csv; never infer a drop from a paste gap; ask for a fresh roster |
| Dec 7 | Scott's uploaded Footballguys / Yahoo / RotoBaller files were only graded, never used in Wk Proj (only FantasyPros was blended) | "how many more weeks until you figure out how to use these rankings" | 0.3 | Weekly build blends every expert file for the week (expert.multi_blend; rules.md rule 11). Save uploads with the standard file names, then rebuild the week (`scripts/build_weekly.py 2026 <wk>`) so Wk Proj includes them; the per-source columns are the like-for-like table for step 0.6 |
| Dec 7 | Both league rosters pasted Dec 6 were used in chat but never saved; the next day the newest roster files were still Nov 25 | "these were both pasted yesterday" | 0.1 | Every roster, lineup, standings or free-agent paste is saved to its file before answering, not only expert files (rule 18); Dec 7 rosters saved as <league>_rosters_2026wk13.csv |
| Dec 7 | Full history sweep: the Nov 28 CBS and Dec 3 Burbs free-agent lists, both Oct 31 league settings pastes (with the Nov 28 trade deadline), the wk8-10 FAAB columns, 29 moves (Nov 4-28), 12 approvals and wk9-12 lineups were never filed | "ensure all historical elements are saved, you keep finding new bugs" | 0.1, Record every decision | Recovered into files (STATE.md "Pastes and history"); raw pastes in inputs/pastes_raw/; trade deadline noted in Trades |
| Dec 7 | Process audit after the Lawrence/Dak grading miss: waiver bids and their results (Kaelon Black $7, Dec 3), trade outcomes (Tyson for Jacobs), roster adds (Ray Davis), Scott's approvals and which PRs were merged lived only in chats; the weather-adjusted wk13 build was logged but never copied to the folder | "audit any other processes that haven't been updated" | 0.2, waivers 8, trades 9, Record every decision | decisions/moves_2026.csv (read by the ledger) and decisions/approvals_2026.csv; STATE.md Open questions for Scott; run log flags builds not copied; rules 5, 7, 18 |
| Dec 6 | Betting lines were captured only when the weekly file was built (nflverse schedule), so game-day line moves never reached Vegas Adj and no source/time was shown | "for betting lines where can we pull that live?" | 0.4, start/sit | src/ffmodel/lines.py pulls the live spread and over/under from ESPN's scoreboard (DraftKings; no key) into every weekly build (Line, Implied Move columns), the preflight LINE line and `scripts/refresh_lines.py`; every line change is logged to data/tracking/lines_log_2026.csv. Player props: not available free (The Odds API paid plan, later) |
| Dec 6 | New sessions didn't know what earlier ones had run and saved (the FantasyPros workaround, source pulls, rebuilds) and redid it | "ensure all these rules are set so the new session isn't replicating work" | 0.0 | STATE.md read-first index + run_log.csv (ffmodel/state.py); weekly_refresh skips when inputs are unchanged; build_weekly saves the FantasyPros snapshot to inputs/expert; preflight counts fantasypros_ecr_ppr files and prints "Already done"; rule 17 |
| Dec 6 | Lawrence vs Dak call made without a weather check (rain at Soldier Field); weather APIs were blocked and the miss wasn't flagged | "pls add weather checks to your rankings" | 0.4, start/sit 4 | Every start/sit answer pulls weather for each outdoor game from the ESPN scoreboard (competitions weather, venue indoor flag; works in this env) and says it in the table; if wind is unavailable, say so. Built in (Dec 6): src/ffmodel/weather.py feeds the weekly file (Weather, Weather Adj) and the preflight WEATHER line |
| Dec 6 | Said there was no week 13 FantasyPros file and that fantasypros.com was blocked; the Friday consensus had been pulled through the dynastyprocess db_fpecr.parquet workaround (src/ffmodel/expert.py) and blended into the Saturday model build (Consensus column), but no CSV was written to inputs/expert | "we built a workaround" | 0.3 | Before calling FantasyPros missing, check the weekly file's Consensus column and the db_fpecr.parquet scrape_date; save the week's ppr-qb/rb/wr/te snapshot as inputs/expert/fantasypros_ecr_ppr_2026wk<N>.csv |
| Dec 3 | Waiver answer said "I have no budgets" and treated waivers as priority order; standings with Waiver Bdgt and Waiver priority were already in inputs/burbs_standings_2026wk*.csv | "it's auction", "this was pasted in yesterday" | waivers 6 | Before any waiver answer, read the newest burbs_standings file for budgets and tiebreak priority; Burbs waivers are FAAB |
| Nov 28 | CBS pickup: his pasted free-agent list was treated as another league because the page footer said Yahoo | "I showed you the top pickups available" | 0.1 | Paste is truth; both leagues are on Yahoo |
| Nov 28 | Goedert recommended, but he is owned (used the Nov 25 roster file, not the paste) | "Goedert is owned" | 0.1, 0.2 | Only pick from the paste; preflight prints roster file age |
| Nov 28 | Answer didn't use his roster (Meyers, Tuten, Lawrence) or his open spot | "I have Meyers, Tuten and Lawrence" | 0.2 | Rebuild roster first |
| Nov 28 | Answered "best this week" when the question was the best upside stash | "factoring in if a player gets hurt ahead of them" | 0.7, waivers 4 | Contingency in every waiver answer; preflight "ahead of him" |
| Nov 28 | Jaguars stacking ignored (he already has Lawrence, Tuten, Meyers, Rodriguez) | wary of more Jaguars | 0.7 | Preflight "STACK" line |
| Nov 28 | Didn't load his Friday Yahoo / Footballguys files or the Friday FantasyPros consensus | "I posted weekly rankings yesterday" | 0.3 | Preflight lists every source with date; flags unfiled uploads and a missing FantasyPros blend |
| Nov 28 | Week label confusion: his league calls this week 11, files say 12 | "this is week 11 upcoming" | 0.3 | Match files on opponents, not labels (preflight slate check) |
| Nov 28 | Herbert called "questionable as of Wednesday"; he had been ruled out Friday | "is Herbert ruled out, you should have the updates" | 0.4 | Web check every answer, QBs of the players included |
| Nov 28 | Model points compared directly with CBS/Yahoo page points and FantasyPros standard scoring | numbers "messed up" | 0.6 | Same-scale rule and per-source table |
| Nov 26 | Model made confident QB calls against every expert and lost (Dak vs Lawrence) | why does the model lose these | start/sit, QB | QB formula refit with Vegas (PR 4) |
| Nov 26 | Trade built around Jacobs, but his owner would never trade him | "he ain't dropping Tyson for Jacobs" | trades 7 | Ask whether a partner would really do it; use eliminated teams |
| Nov 21 | "Brissett started most of the season"; he had started 1 game | fact correction | facts | Rule 12, `check_rules.py facts` |
| Nov 19 | Advice said Walker "plays tonight" from pasted text | game day wrong | 0.5 | check_schedule.py |
| Nov 18 | Waiver bid sized on an untested +2.5 bump (Andrews) | overpaid | waivers 6 | Rule 8 |
| Nov 17 | **Warren for Pickens.** TY Dolla $ign proposed Pickens for Warren straight up. We said "slight yes, but they lose, so they won't accept" (they had already offered), then "I'd accept", then pushed Warren + Meyers, then said the edge was small and steered to Tyson + Meyers for Jefferson. No deal was made. Since then Pickens scored 23.8 and 11.7 PPR in weeks 11-12, Warren 4.9 and 5.6 (2 games, nflverse). | "I should have made it in hindsight" | trades 3, 4, 8 | An offer on the table is compared with no trade; a counter must beat it after the chance of losing it; first line yes/no |
| Nov 17 | Trade finder offered keep-list players (Dowdle, Johnson) and injured Walker | "we already built this in" | trades 1 | Rules 1, 2 |
| Nov 17 | Told him to drop Bass, his only kicker; assumed Kamara add he never made; suggested Mendoza while Dak was his backup | "I won't have a kicker", "I don't have Kamara" | 0.2, streaming 4 | Roster ledger, rule 4/7 plan check |
| Nov 17 | Shutdown risk (Tyson, Taylor) not priced | "you don't think JT will get shut down?" | trades 6 | Shutdown factor in trades and football factors |
| Nov 17 | "Mayer if Bowers misses" answered from a league average | backup history | 0.7 | Contingency from the player's own games without the starter |

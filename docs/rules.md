# Standing rules (Scott)

Enforced by `scripts/check_rules.py` (run at the end of `scripts/weekly_refresh.py` and by `trade_finder.py`).
Add a rule here AND in check_rules.py when Scott gives a new one.

1. Keep-list (`data/input/trade_keep.txt`: Dowdle, Emmett Johnson): never offered, never dropped.
2. Never offer an injured player (Out / IR / Doubtful) in a trade.
3. News that mentions "Scott" in `data/input/news_2026.tsv` outranks the injury feed until a newer official report; the rankings must show it.
4. Add/drop advice must fit the Yahoo roster (15 spots + IR; 1 QB, 2 RB, 3 WR, 1 TE, 1 FLEX, 1 K, 1 DEF) and never leave a starting slot without a player. Check with `check_plan()` before advising.
5. Model changes (e.g. adding snap share to TE projections): adopt only if the leave-one-season-out average miss drops by at least 2% on 2018-2025 (or every season the model backtest covers), measured against the model's own projections, not a simpler points-only baseline, report the numbers to Scott first, and log the result in `docs/technique_backlog.md`. Exceptions Scott approved anyway are listed in `/mnt/project-files/ff-model/decisions/approvals_2026.csv` (Dec 6: Weather Adj in Wk Proj, merged; Lineup Out Adj in Wk Proj, PR 11, not merged as of Dec 7).
6. Tell Scott when data is stale or missing; label guesses; the Wednesday injury report overrides unconfirmed news.
7. Before ANY add/drop advice, run `PYTHONPATH=src python3 scripts/check_rules.py plan <week> "Add1,Add2" "Drop1"`. It checks this week and next with byes and injuries counted (a player on bye or Out does not fill a starting slot), the roster cap, the keep-list and K/DEF/QB/TE availability. If it prints a problem, do not give the advice. The roster used is `burbs_rosters_2026wk<N>.csv` plus `data/input/burbs_my_moves.csv` and the `confirmed` Burbs rows of `/mnt/project-files/ff-model/decisions/moves_2026.csv` (moves Scott has confirmed; src/ffmodel/ledger.py).
8. Waiver bids, add/drop and trade advice use only numbers the pipeline produced (ROS / weekly files, trade_finder, playoff_sim). A hand-applied adjustment (e.g. the Nov 17 "+2.5 Brissett bump" on Andrews) must be shown as a separate line: "untested adjustment: +X a game, based on N games", next to the pipeline number, and the bid must be sized off the pipeline number unless the adjustment has passed rule 5. (Added Nov 18 after Scott overpaid for Andrews on an untested bump.)
9. Player teams come from this season's NFL rosters. A player on no 2026 roster with no 2026 games (released/unsigned, e.g. Tyreek Hill) is dropped from the rankings, never shown under his old team.
10. Use data already on file before saying it is missing: league schedule (playoff_sim.py SCHED), standings and rosters in data/input, FAB history (Nov 16 transactions paste), league settings (config). Burbs playoff odds come from playoff_sim.py only.
11. Expert consensus SPLIT blend (Nov 19, Scott approved): src/ffmodel/expert.py. Per position, one expert weight when the model is above consensus (mostly defer) and one when below (keep the model's fades). Weekly: all four positions. ROS: RB/WR/TE; QB model only (under 2%). Edge column: Fade = model 2+ below consensus (historically right 50-76%), Model high = 2+ above (right 25-44%). Weekly only blends when that week's Friday snapshot exists (Saturday run). Preseason blend for 2027 to be refit the same way. **Dec 7 2026 (Scott): weekly blend now uses every expert file for the week** (FantasyPros + Footballguys + Yahoo + RotoBaller from inputs/expert/, each on the model's scale, equal weights; model 0% when above the expert average, 25% when below; FantasyPros-only blend when fewer than 2 sources). Weeks 11-13 held out: 5.35 model, 5.26 old blend, 5.23 new; beats FP/FBG/RotoBaller head-to-head, ties Yahoo. docs/results/multi_expert_blend_2026-12-07.md. Save Scott's files with the standard names (fbg_weekly_2026wk<N>_<pos>_<league>.csv, yahoo_weekly_2026wk<N>_<league>.csv, rotoballer_weekly_<pos>_rank_2026wk<N>.csv) or the build won't find them; rebuild the week after a new upload.
12. Facts before claims (Nov 21, after a reply said Brissett had "started most of the season"; he had started 1 game). Any statement about a player's situation (who his QB is, how many games, recent stats, injuries, team record) is checked against the data in the same turn before it is written: `PYTHONPATH=src python3 scripts/check_rules.py facts "<player>"` prints his game log with the starting QB of each game. If the data is not on file, say so plainly and ask Scott for it ("I don't have that data, can you provide it?") instead of guessing (Scott, Nov 21). The weekly file's QB Context column (games and PPG with the current QB vs others, flagged "new QB, small sample" at 2 games or fewer) is the standing version of this check; check_rules fails if it is missing.
13. Save answers, don't re-run (Nov 21, Scott: "I need the model to learn to save tokens"). Before answering a question, check `docs/answers.md` (and `docs/technique_backlog.md`) for the same or a close question and reuse that answer, saying which date it is from. Rerun a study only if Scott asks for fresh numbers or the data changed enough to matter. After answering any new question with data, add one entry to `docs/answers.md` (question -> answer with n -> script) in the same turn, and copy it to /mnt/project-files/ff-model/answers.md. When a later answer corrects or sharpens an earlier one, edit that entry in place (note what it was) so the bank holds the best answer, not a stack of versions.
14. Study protocol (Nov 21, after a test plan defaulted to 2018 without checking). Every study or model test, before it runs:
   a. Window: start at the first season ALL of its inputs exist, from the data-coverage table at the end of this file (stats 2006, injury reports 2009, snaps 2012, ECR 2020), using FF_DATA=data_2006 FF_FIRST_SEASON=2006. A shorter window needs a stated reason in the script docstring and the reply (e.g. "2012+ also run because the passing era changed"); when in doubt run both and report both.
   b. Pre-register: write the hypothesis, the few variants to try and the metric in the docstring before looking at results. No fishing through permutations.
   c. Validation: leave-one-season-out; for anything that would change the model, also keep the latest full season (2025) as a final untouched check. Adoption only via rule 5.
   d. Report: the window, sample size n, and the result vs the baseline; then log it in answers.md / technique_backlog.md (rule 13).
15. Decision workflow (Nov 28, after a CBS pickup answer Scott had to correct eight times). Every lineup, start/sit, waiver, stash, trade, streaming, playoff-odds or draft answer follows `docs/decision_workflow.md`, step 0 first, with no prompting from Scott:
   a. Scott's paste (roster, lineup, free agents) is his league's truth; pickups come only from his pasted free-agent list. Both leagues are on Yahoo.
   b. Run `PYTHONPATH=src python3 scripts/check_rules.py preflight <cbs|burbs> "Player A,Player B"` on every player the answer names. It lists the newest FantasyPros, Yahoo, Footballguys and RotoBaller files with their dates, flags any source more than 2 days old, checks each file's opponents against this week's schedule (never trust a week label), flags unfiled uploads and a missing FantasyPros blend, and prints kickoffs, byes, same-team stacking and who is ahead of each player. Put every "SAY IN REPLY" line in the answer; a BLOCKER means stop and ask.
   c. Web check injury news and official game statuses for every player named, their QBs and the starters ahead of them, and quote the source and time. Give the game-day weather for every outdoor game named (preflight WEATHER line: source and fetch time; Dec 6 2026); if sustained wind is unknown with gusts 15+, check a forecast on the web. Quote the betting line from the preflight LINE line (live ESPN/DraftKings spread and total with fetch time; Dec 6 2026); if it says the implied total moved 1.5+ since the build, run `scripts/refresh_lines.py --rebuild` first.
   d. Compare numbers only within one scale; show a small per-source table with each source's date.
   e. Give one recommendation, brief reasons, and the conditions that would flip it. Never make up a number; if data is missing or unclear, say so and ask Scott.
16. Corrections log (Nov 28, Scott: "the steps should all be done rather than me walking through it"). Each time Scott corrects an answer, add a row to the corrections log in `docs/decision_workflow.md` in the same turn (what went wrong, what he said, the step that covers it, the fix), and add or sharpen that step. These rules and the project instructions must say the same thing; if one changes, change the other.
17. Reuse saved work (Dec 6 2026, Scott: "the new session shouldn't replicate work... use less tokens by not rerunning
   processes that were run and saved"). Every session reads `/mnt/project-files/ff-model/STATE.md` first. It lists, per
   NFL week, the expert files saved, the model outputs built (with times and whether FantasyPros and weather are in them),
   unfiled uploads, the last runs, the code branch to use and the active workarounds. Reuse a listed output unless one of
   its inputs changed; `weekly_refresh.py` skips itself when its inputs fingerprint is unchanged (`--force` to override).
   Every run that saves something is logged (`ffmodel.state.log`, automatic in weekly_refresh, build_weekly, build_ros,
   playoff_sim, trade_finder; `scripts/state.py log` for anything else), and each upload is recorded with
   `scripts/state.py file-upload` once saved. A new workaround goes in STATE.md's Workarounds list and in
   decision_workflow.md.
18. Record every decision (Dec 7 2026, after a grading session guessed Scott's week 13 QB because the final call lived only
   in chat; Scott: "audit any other processes that haven't been updated to avoid this"). A decision or fact that exists only
   in a chat is written to a file in the same turn: every pasted roster, lineup, standings or free-agent list -> its file in the project folder
   before answering (`<league>_rosters_2026wk<N>.csv`, `inputs/<league>_standings_2026wk<N>.csv`, `free_agents_<league>_2026wk<N>.csv`;
   Dec 7, Scott: "these were both pasted yesterday"); final start/sit -> `decisions/lineups_2026.csv`; adds, drops, FAAB bids,
   IR moves and trade offers with their outcomes -> `decisions/moves_2026.csv`; Scott's approvals of rules, model changes and
   2% exceptions, with PR and merge status -> `decisions/approvals_2026.csv`; anything we still need from him -> STATE.md
   "Open questions for Scott". A feature is live only once its PR is merged into main. A model number quoted in an answer
   must be in a file in the project folder (the run log flags `NOT COPIED`). See decision_workflow.md "Record every decision".

## Data coverage (check before choosing a study window, rule 14)

Long set: FF_DATA=data_2006 FF_FIRST_SEASON=2006 (default data/ starts 2012). Verified Nov 21 2026 from the cached files.

| Data | First season | Used for |
|---|---|---|
| Player game stats (player_stats / player_weeks) | 2006 | points, targets, carries, attempts, QB of each game |
| Team weekly stats, schedules, scores, Vegas lines | 2006 | team record, implied points, QB quality |
| Weekly rosters (ACT / RES / INA) | 2006 | IR stints, active status |
| Depth charts | 2006 | starter / backup role |
| ff_opportunity (expected points) | 2006 | xFP role trend |
| Injury reports (game status + practice) | 2009 | play chance, injury history |
| Snap counts | 2012 | snap share |
| FantasyPros consensus (ECR) | 2020 | expert blend |
| Paid weekly expert files (FBG, RotoBaller, Yahoo) | 2026 wk 11 | scorecard only |

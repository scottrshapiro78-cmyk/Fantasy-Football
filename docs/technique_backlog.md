# Technique backlog

How new prediction ideas get into the model: each one is written down here, tested on past seasons, and
adopted only if it lowers the average miss out of sample. Rejected ideas stay listed so they are not retried.
`scripts/scorecard.py` scores every week's projections after the games (data/tracking/accuracy_log.csv), and
the biggest misses each week are the main source of new ideas.

## Open items before the 2027 draft (moved from the project folder README, Dec 6 2026)
1. **Blend expert projections?** Decide whether QB/RB projections should lean on expert (Rotoballer) projections, e.g. 70% expert / 30% model. In 2026 through week 8 Rotoballer ranked QBs (0.46 vs 0.13) and RBs (0.53 vs 0.45) better; the model was as good or better at WR and TE. Re-test on the full 2026 season in January, decide before August.
2. January rerun on the final 2026 season (look-back, replacement depth, defensive coordinator changes from Scott).
3. Value upgrades 3-4 (weekly season simulation; playoff-week weighting) in January; upgrade 5 (positional cliff) before August.
4. Offseason: free agency, NFL draft rookies, 2027 schedule and byes (March-May).
5. August: depth charts load automatically; list announced suspensions in data/input/suspensions_2027.csv (Player, Games); load player-specific prices / ADP; confirm one Yahoo DST total.
6. August: get sportsbook season team totals (win totals or team points) and apply them to QB projections only; 2021-25 best case cut the QB miss 12% (docs/technique_backlog.md item 0b). Scott decided (Nov 15 2026): do NOT show High/Low ranges on the draft boards; show injury risk only (boards already carry Injury Risk 0-100; add a plain Safe / Medium / Risky label from it). In August Claude should look up the 32 sportsbook win totals itself (they sum up new coaches, rebuilt lines, QBs back from injury) and cite the source; Scott does not need to supply them. Scott also wants coaching and offensive line changes (new head coach, coordinator, O-line coach, rebuilt line) considered on top of Vegas: tested Nov 15 2026 (scripts/study_team_changes.py, results in docs/technique_backlog.md): new head coach, new QB, QB back from injury and line turnover do NOT improve projections, alone or on top of Vegas, so they are notes only. Line coach and play-caller changes are still untested for lack of a history source. At minimum flag each affected team's players in the board Note column.


Note (Nov 18): for Burbs playoff odds use scripts/playoff_sim.py. It holds the real pasted schedule for weeks 9-14 (all teams). playoff_odds.py only knows Scott's own opponents and draws everyone else at random.

## Adopted (with the test that justified it)
- Role trend for RBs / TEs, usage luck for WRs / TEs, schedule strength (ros.fit, 2021-25)
- Healthy scratches count as zero usage, RBs (MAE 3.13 -> 2.87)
- Next man up, player-specific and shrunk to league average (2018-25, all four positions better than flat)
- QB change effect on RB / WR / TE (2019-25)
- Vacated work after a fresh long-term injury, RB 0.3 / TE 0.4
- Questionable play chances by last practice (2018-25, 2,933 cases) (kept for kickers and as a fallback)
- Questionable play chance by injury type, position, recent missed games and team record (ffmodel/playchance.py; ADOPTED Dec 1 2026, Scott): fitted on 2009-2025, 7,628 cases, leave-one-season-out Brier 0.0645 -> 0.0599. 2026 weeks 1-12 out of sample (59 Questionable starters-level players): Brier 0.2066 -> 0.2054, about even. Watch: the model says 80% for Questionable + limited practice; 2026 so far 63% (38 cases) and 2022-25 71%, so recent years run a bit below it. If it stays low through week 17, add a recent-seasons term.
- IR with no timeline: 0.3 of value after the 4-game minimum (2021-25, n=63)
- Injury return dates from ESPN's injury page on every run (Nov 15 2026); fill-in QBs valued only until the regular starter is due back
- RB depth-chart moves and short fill-ins (Nov 15 2026): RBs who lost the lead job while healthy x0.85 (n=21, miss 2.24 -> 1.88); new lead backs get a note only (n=52, model already unbiased: 10.1 vs 10.0); the next RB / TE on the depth chart gets his own fill-in bump for the 1-2 games a lead is out, spread into ROS PPG
- Weekly QB formula refit (Nov 26 2026, scripts/study_consensus_misses.py): Vegas 0.45 vs team's usual + 0.21 vs league, matchup 0.09, Base PPG x0.66, Questionable -0.8, back from a missed game -6. Miss 6.23 -> 6.09, start/sit disagreements with consensus right 45% -> 54% (2+ pts)
- WR depth-chart moves (scripts/study_new_starter.py, 2021-25): new starters +0.75 (model ran 0.9 low, n=119); WRs dropped from the starters x0.85 (model ran 1.3 high, n=47, miss 3.16 -> 2.9)

## Tested and rejected
- TE targets per game and TE snap share in rest-of-season projections (Nov 18-19 2026, scripts/study_te_targets.py).
  Nov 18 on 2019-25 (n=421, data from 2012): vs the model, targets +0.6% (worse), snaps -0.2%. REJECTED then.
  Nov 19 long run (FF_DATA=data_2006 FF_FIRST_SEASON=2006: data 2006-26, model backtest 2015-25, n=650; 2013-14 fail
  because the DST model needs snap data from 2013): model as-is 2.165, model refit 2.202; +targets 2.183 (-0.9% vs refit,
  REJECTED); +snap share 2.129 (-3.3% vs refit, -1.7% vs as-is; better in 8 of 11 seasons). Then fitted INSIDE the model
  (k/u/r/s grids plus a snap weight, leave-one-season-out, 2015-25, n=650): 2.167 without snaps vs 2.168 with (+0.1%).
  The earlier -3.3% came from the straight-line recalibration, not from snaps. REJECTED. Gesicki's 9.2 stands.
- ROS value: steadier replacement-level anchor (the anchor's per-game option value x median games of the five players around replacement, so one injured player at replacement can't shift a position; Nov 16 2026, scripts/study_replacement_anchor.py, 2021-25 at weeks 8-11, 20 cases per league): cross-position rank correlation with actual ROS value fell (Burbs 0.660 -> 0.646, CBS 0.673 -> 0.663; better in only 8 and 7 of 20 cases), RB error rose (Burbs 11.5 -> 13.4). Week-to-week steadier (RB top-12 jump 7.2 -> 6.4) but less accurate. Kept as value(robust_base=False)
- Discounting a player's role when a teammate returns (worse MAE)
- Expert-rank blend in season (re-test set for Jan 2027 with a full season of weekly ranks)
- Preseason: team-down correction from last season's team scoring or last season's Vegas implied points (Nov 15 2026, scripts/study_preseason.py, 2021-25 out of sample, drafted pool n=694): miss 2.76 -> 2.78, no gain at any position
- Preseason: player-specific boom/bust ranges from age, experience, team change, games missed, TD luck: predicted width had zero correlation with the actual miss (-0.11 to 0.02). A one-size 80% range per position (about +/- 4 to 5 PPG) is as good
- Vacated work for WRs (no gain)
- Projecting every new WR starter at a starter's level (floor of 6-9 PPG): miss rose from 3.05 to 3.26-3.68. New starters split: a quarter finish under 4.3 PPG, a quarter over 10.7
- Less weight on the preseason number for breakout players (Nov 15 2026, scripts/study_breakout.py). 2021-25, 6+ games, workload 1.5x the preseason number and 10+ pts: 87 RBs, 63 WRs, 58 TEs. The current model was within 0.3-0.7 pts of unbiased (RB MAE 3.80); halving the preseason weight overshot by 0.9 (MAE 4.08); workload in place of the preseason number overshot by 2.8 (MAE 4.72). Same pattern at WR and TE and in 4 of 5 seasons for RBs. Breakouts fade more than their workload suggests.

## To test (rough order of expected value)
0. Expert comparison (Scott's paid rest-of-season rankings, first snapshot Nov 15 2026, scripts/compare_expert.py; the paid list itself is kept out of the repo). Rank agreement 0.83-0.91 by position. Three patterns where the model sits apart, each to test: (a) WRs stepping in for long-term injured starters: the model gives WRs no vacated work; (b) temporary starters valued as if they keep the job (a QB filling in while the starter is week to week); (c) "Out" on the report defaults to a one-week absence when news says longer. Score the expert This Week column against the model's weekly snapshot each week Scott pastes it; a blend is adopted only if it beats the model alone over 4+ weeks.
0b. Preseason Vegas team totals for QBs (August 2027). Best case using the season's own game lines (not knowable in August): QB miss 2.68 -> 2.36 (-12%), RB 2.92 -> 2.87, WR and TE nothing, all positions 2.76 -> 2.69. Preseason win totals / team point totals would capture part of that. Needs the August sportsbook team totals (Scott to paste, or a source the network allows); apply to QBs only, about +0.3 to 0.5 PPG per implied point above average.
1. (Play chance by injury type: ADOPTED Dec 1 2026, see above)
2. Weekly projection range (floor / ceiling) per player from his own volatility, for start/sit in must-win weeks
3. Role change for WRs traded mid-season (targets share on the new team after 1-2 games)
4. Backup QB play rate fitted from history instead of the flat 10%
5. Weather (wind 15+ mph, heavy rain) on QB / WR / K, from game forecasts
6. Snap share and routes run as an earlier role signal than expected points
7. Opponent pass/run funnel (defense strong one way, weak the other) rather than one number per position
8. Team pace and pass rate over expected as a matchup input
9. Offensive line injuries on RB output (tested Dec 6 2026 with teammates out: RB -5.5% when 2+ OL starters sit; in Wk Proj as a rule 5 exception)
10. Betting player props as a second opinion on the weekly number (needs a source the network allows)
11. Correlation between teammates in the playoff sim (QB and his WR rise and fall together)

## Schedule
- Every Tuesday run: score last week, log it, read the 20 biggest misses and tag each as injury news,
  role change, or noise. Three or more misses of the same kind in a month = new backlog item.
- First run of each month: test the top untested item and search for new published methods.
- January: full-season review, re-test everything marked rejected with the extra season.

## Tested Nov 15 2026: known-in-August team changes (scripts/study_team_changes.py)
2021-2026 out of sample (2026 = 8 games), drafted pool, burbs scoring. Flags: new head coach (47 team-seasons),
new week-1 QB (62), QB back from injury (20), offensive line turnover (share of last year's line snaps gone; avg 28%).
Average miss with a correction fitted on earlier seasons: model 2.80; +new_hc 2.80; +new_qb 2.81; +qb_back 2.80;
+ol_turn 2.79; all together 2.83; Vegas best case 2.71; Vegas + all flags 2.75. REJECTED: none beats the model, and
adding them to Vegas makes Vegas worse. Raw patterns seen but not reliable out of sample: QBs starting for a new team
missed by -2.3 PPG (n=17); WRs on top-third line-turnover teams -1.3 vs -0.4 on bottom third.
NOT TESTED: offensive line coach and play-caller changes. No reliable history source reachable (Wikipedia season
pages fetched for 2020-26 did not return the staff boxes). Needs a team-by-season list (season,team,new_oc,new_ol_coach)
in data/input/coach_changes.csv; the script picks it up automatically.

## Tested Nov 16 2026: player-specific in-season injury odds (scripts/study_injury_conditional.py)
10,384 at-risk player-weeks, weeks 9-17, 2018-25 (played week w-1; event = misses week w). Flat rate 7.8%.
In-sample groups: clean (no tag, no missed games) QB 6.0 / RB 6.9 / WR 6.0 / TE 7.2%; played through an injury tag
6.8 / 9.2 / 12.0 / 13.1%; just back from a missed game 11.1 / 11.5 / 14.4 / 18.5%. Age, heavy workload and last
season's missed games: no reliable effect (heavy-workload players miss slightly LESS).
Out of sample (fit 2018-23, score 2024-25): Brier flat vs model QB .0731/.0721, RB .0490/.0488, WR .0548/.0548,
TE .0818/.0818. Rest-of-season share of weeks 10-17 missed: MAE flat vs model QB .215/.196, RB .161/.158,
WR .169/.161, TE .189/.192; only QBs separate (missed time earlier: 34% vs 12%, mostly job security).
REJECTED for the sim: signals are short-lived (next week or two) and the weekly rankings already use the current
injury report; no reliable rest-of-season gain. Keep the flat position rate.

## Added Nov 17 2026 (from live mistakes; test before adopting, report to Scott first)
- QB -> TE/WR target lift: pass-catchers' targets and points by QB (Brissett TE usage; Cousins +4.5 for Jefferson). Backtest by QB identity, shrunk by games.
- Backup uplift from the player's own games without the starter, shrunk toward the league TE2 +1.3 / RB2 average.
- Playoff-week availability by team elimination (shutdown risk): eliminated teams' lead RB plays 74% of weeks 15-17 vs 87%; backups do not gain (tested Nov 17).
- Snap share for TEs: tested, +2% only, not adopted.

## QB change -> TE/WR/RB effect (tested Nov 18, scripts/study_qb_change.py)
359 QB-change events since 2021 (79 TE, 174 WR, 106 RB), leave-one-season-out. Feature: change in the QB's TE (or WR) target share x the player's share of his position.
TE: -1% to -4% MAE (worse than no adjustment). WR: +0.4% to +1% (lead WRs +5% MAE, tiny sample). RB with QB carries: -0.5%. None clears the 2% rule: REJECTED, not wired in.
Brissett TE share 0.30 vs Lamar 0.31 (league 0.22): by this spec no lift for Andrews.
Restricted rerun (Nov 18): TE only when incoming QB TE share > league (n=30): -2.1% MAE; and up vs old QB (n=14): -11%. RB only when incoming QB carries > league avg 3.4/g (n=39): -1.1%; and up vs old (n=18): +0.7%. Still rejected.

## Longer data (2006+), all positions (tested Nov 19, scripts/study_long_data.py, study_weekly_long.py, study_waivers.py)
- ROS (after week 10, 2015-25 backtest): refitting k/u/r/s on 2015-25 vs production (fit 2021-25): QB +0.3%, RB -0.5%, WR +0.2%, TE +0.5%.
  Extra terms: snap share 0 to +0.5% worse; WR/TE targets per game, RB touches: no gain. REJECTED, production weights stand.
- Preseason, graded 2019-25: ridge trained 2012+ (production) QB 2.53 / RB 3.00 / WR 2.70; ridge 2006+ 2.58 / 2.98 / 2.74;
  LightGBM 2006+ 2.67 / 3.06 / 2.77. Older seasons do not help (only RB -0.6%); LightGBM worse everywhere. Keep ridge 2012+.
- Weekly (2006-25, simplified replication): production matchup/Vegas weights are 0.6-1.0% worse than no adjustment.
  Refit (much less matchup, more Vegas: QB 0.30/0.225, RB 0.05/0.25, WR 0.10/0.10, TE 0.05/0.125) beats production by
  0.7-1.65%: under the 2% bar. Not adopted; candidate if Scott wants it.
- Waivers (2006-26, undrafted pool, decision weeks 3-12, top 3 per position): season-to-date PPG is the best single pick
  signal (hit rate RB 75%, WR 63%, TE 64%, QB 52%); last-3 next; last-week points and usage jumps are the worst
  (usage jump hit rate ~30%). A ridge blend of all signals adds 0-1 point of hit rate. No change to add/drop logic.

## Expert consensus blend (tested Nov 19, scripts/study_expert_blend.py) - ADOPTED Nov 19 where it passes (Scott)
FantasyPros consensus rankings (ECR), free archive: raw.githubusercontent.com/dynastyprocess/data/master/files/db_fpecr.parquet
(weekly snapshots late 2020 to now, updated weekly). ECR is a rank, so the expert order gets the model's own sorted numbers;
blend weight w picked leaving the graded season out. MAE model -> blend:
- Preseason 2021-25: QB 2.75 -> 2.44 (-11.2%, w 1.0), RB 2.91 -> 2.81 (-3.4%, w .5), WR 2.77 -> 2.64 (-4.6%, w .9), TE 2.36 -> 2.22 (-6.1%, w .9)
- ROS after wk10, 2020-25: QB -2.1% (w 1.0), RB -2.9% (w .65), WR -1.7% (w .55, under bar), TE -3.2% (w .9)
- Weekly wks 5-17, 2020-26 (simplified weekly model): QB -4.5%, RB -4.2%, WR -3.9%, TE -2.8% (w .8-1.0)
Caveats: weekly base is the simplified replication, not build_weekly itself; ROS snapshot can include week-11 injury news the backtest model lacks.
- Retest vs the real weekly model (base = ROS formula from ros_history_wk9-11, predicting weeks 10-12, 2021-25, + production
  matchup/Vegas): QB -5.4% (w 1.0), RB -2.9% (w .9), WR -3.5% (w 1.0), TE -0.1% (rejected). Wired in: weekly QB/RB/WR, ROS QB/RB/TE.
- Note: ros_history_wk{t} files hold games THROUGH week t (not t-1). study_long_data's ROS grading counted week t in both "so far"
  and "after"; same for every variant, so the comparisons stand, but absolute MAEs there are slightly optimistic.
- Disagreement study (Nov 19): gap 2+ PPG, model HIGHER than consensus -> model closer only 25-44% (weekly/ROS/preseason);
  model LOWER -> 50-60% (slump fades 76%, below-hype breakouts 65%; role-up + model higher only 33%).
  Split blend (expert weight by direction, LOSO) vs same-weight blend: ROS RB -3.9% vs -2.8%, WR -2.8% vs -1.7%, TE -3.3% vs -2.8%;
  weekly RB -3.9% vs -2.9%, WR -3.8% vs -3.5%, TE -3.2% vs -0.1%; QB no gain (experts better both ways). ADOPTED Nov 19 (Scott), with an Edge column.

## QB QUALITY adjustment (tested Nov 21, scripts/study_qb_quality.py) - REJECTED
Pre-registered (rule 14). QB quality = career passing fantasy pts/attempt to date (2006+ and 2012+ ratings; sanity: Lamar +24%, Mahomes +17%,
Brissett -14%, Huntley -27% vs league). Model's own week-11 ROS projections 2015-2025, RB/WR/TE, 2,729 player-seasons (~19% had a QB change).
V1 current QB vs this season's QBs: -0.2% / -0.1% (worse), 2-3 of 10 seasons better. V2 + last season's QBs: 0.0% / +0.1%, 2025 holdout -0.6%.
V3 ORACLE (QBs he actually had after the cut): -0.1% / -0.1%. Even perfect knowledge of future QB quality does not cut the miss:
the model's role and recent-usage terms already absorb it (targets/xFP move with the QB). On QB-changed players only: 3.36 -> 3.36-3.45.

## Why the model loses its arguments with the experts (tested Nov 26, scripts/study_consensus_misses.py) - QB ADOPTED
Trigger: week 12 Dak 20.6 vs Lawrence 19.1 while every source had Lawrence ahead (JAX implied 31.5 vs DAL 29, Dak 29.9 last 3).
Data: 2021-2026 weeks 5-17 (2026 through wk11), fantasy-relevant pool per week (top QB20/RB40/WR50/TE18 by model or by
FantasyPros), Burbs scoring, base = the production ROS formula at t-1. Leave-one-season-out median regression.
FantasyPros used ONLY to grade: same-position pairs where the model's order and the consensus order differ, who was right.
- Before: when the model and consensus disagreed on a pair the model was right 43% (QB), 43% (RB), 44% (WR), 46% (TE);
  with the model's margin 2+ points, 45-49%. 2026 QBs: 35% (17 of 48).
- Hypotheses: (1) too much recent form: NO. QBs have no last-3 term; a last-3 term gets a small POSITIVE weight (+0.13).
  Dak's number came from his season average, not his streak. (2) Vegas ignored: YES for QBs. Fitted 0.41-0.45 per implied
  point above the team's usual + 0.21-0.25 per point above the league average (production: 0). (3) Matchup over-weighted for
  QBs: YES, fitted 0.09-0.17 vs production 1.0 (the line already prices the defense). (4) Shrinkage: YES, Base PPG fits at a
  slope of 0.64-0.66 for QBs (0.74-0.88 other positions): weekly spread is narrower than the base implies.
  (5) Pre-game injury facts: Questionable-and-plays -0.4 to -0.8, back from a missed game -5.8 (QB, n=56), -1.2 RB, -1.4 WR.
- QB (vegas + shrink + injury tags): miss 6.23 -> 6.09 (-2.3%, 5 of 6 seasons), disagreements right 43% -> 50%, at 2+ points
  45% -> 54%, 2026 35% -> 71%. Model alone now equals consensus on QBs (6.09 vs 6.07 on the model's scale). ADOPTED
  (build_weekly QB_CAL, coefficients fitted on all six seasons). Week 12 rerun: Lawrence 22.4, Dak 20.9.
- RB -0.4%, WR -2.0%, TE 0.0% with the same terms; adding fresh teammate absences RB -1.3% / WR -2.2% / TE +0.1%, and RB
  disagreements 43% -> 46% (2+ points 47% -> 50%). Not adopted: under the 2% rule or overlaps the existing Teammate Out Adj
  (production's fill-in bumps, which this backtest base does not include). RB/WR "model high" calls stay weak (33-39% right):
  the experts know about role changes the box scores don't show yet; usage share last game/last 3 did not help.
- Andrews (wk5-11): the model was BELOW consensus every week (8-9 vs TE13-17) and he scored 1.4-5.3: those fades were right.

### Nov 27 2026: role signals for weekly RB / WR / TE (scripts/study_rb_role.py) - NOT ADOPTED
Same test as above (leave-one-season-out 2021-2026, weeks 5-17, Burbs, graded on FantasyPros disagreements). No expert input.
Signals, all known before kickoff: snap share last 3 / last game vs season (nflverse snap counts), carry and target share
trends, red-zone (inside 10) and goal-line (inside 5) share from play-by-play, committee size, depth-chart rank this week
(new lead / lost lead), own Limited practice, same-position teammates Questionable/Doubtful/Out weighted by their work share,
1st / 2nd game back from a missed game.
| RB variant (miss vs production 5.93) | miss | change | disagreements right | 2+ pts right | 2026 2+ pts |
|---|---|---|---|---|---|
| production (study version) | 5.93 | - | 43.2% | 46.6% | 41.0% |
| Vegas + shrink + injury refit | 5.90 | -0.4% | 43.2% | 46.2% | 40.2% |
| + snap trend | 5.88 | -0.8% | 44.1% | 45.7% | 41.4% |
| + carry / target share trend | 5.90 | -0.5% | 43.0% | 45.5% | 38.6% |
| + red zone / goal line | 5.92 | -0.1% | 42.7% | 44.9% | 37.0% |
| + committee / depth chart | 5.89 | -0.5% | 43.1% | 45.4% | 39.3% |
| + practice / teammates sitting | 5.85 | -1.3% | 45.5% | 49.0% | 48.1% |
| + ramp-up after missed games | 5.91 | -0.3% | 43.0% | 46.3% | 40.4% |
| all role signals | 5.86 | -1.0% | 45.3% | 49.6% | 41.6% |
| best subset (snap last game, depth moves, teammates, xFP, 1st game back) | 5.82 | -1.7% | 46.1% | 49.7% | - |
- RB: nothing clears 2%. Nearly all of the gain is "teammate likely sits", which production already prices through Teammate Out
  Adj (the study's production column leaves it out). With a proxy for it in the baseline, the best subset is -1.5% and the
  role-trend part alone is about -0.5%. Useful signs (median coefficients): +1.9 for a new lead back on the depth chart,
  -1.1 to -1.3 for losing the lead, +5.5 per 100% jump in last-game snap share, -0.8 to -1.1 in the first game back.
  Red-zone/goal-line share adds nothing beyond what expected points (xFP, already in Base PPG) carry.
- WR: the refit alone is -1.9%; + snap trend -2.1% (5/6 seasons, 2025 5.79 -> 5.68), + teammates -2.2%. The role part adds
  only about 0.2%, and 2026 calls with a 2+ point margin get worse (59% -> 49-53% right). Not adopted; revisit with 2026 final.
- TE: -0.5% at best; all signals together +1.0% (overfit). Not adopted.
- Why RBs stay hard: the experts' edge is information that is not in free data before kickoff (coach comments on who
  starts, beat-writer reports on the split). The free role data mostly restates what xFP and the teammate terms already have.
  Next candidates: scrape-free news tags from news_2026.tsv ("lead back", "workhorse", "timeshare") as a feature, once there
  are enough tagged weeks to backtest (needs history before 2026), and FTN/participation route data (2022+) for receiving backs.

## Kicker ROS: offense opportunity, opponent defense, venue (tested 18 Nov 2026, not adopted)
Team-game kicker points 2021-2025 (Burbs scoring), weeks 4+, predicted from same-season to-date rates (shrunk 4 games
to the league mean), linear fit, leave-one-season-out MAE (2026 wk 4-10 as a holdout check):
- M0 team kicker pts to date 3.662 (2026: 3.716)
- M1 + offense opportunity (drives to opp 30, red-zone FG rate, PATs) 3.653 (-0.25%; 2026: 3.747, worse)
- M2 M1 + opponent defense allowed (K pts, range drives, RZ stalls, PATs) 3.657 (+0.1% vs M1); defense K pts only 3.649 (-0.1%)
- M3 M1 + venue (indoor +1.0 pt/g, home +0.4, December outdoors ~0) 3.632 (-0.6% vs M1; 2026: 3.759, worse)
None clears the 2% bar. Opponent defense: kickers facing the softest third of defenses averaged 8.4 pts vs 7.7 against the
toughest third, but the to-date defense rate adds no out-of-sample accuracy. Scripts: scripts/kicker_study/
(output: /mnt/project-files/ff-model/kickers/kicker_ros_2026_wk11.csv).

## Studied Nov 19 2026: late-season shutdowns on teams out of the race (scripts/study_shutdowns.py)
Stars (PPR PPG weeks 1-13: QB12/RB24/WR30/TE10), 2013-25, who played in one of their team's last two games before week 14.
"Nagged" = Q/D/Out on the report in 2+ weeks of weeks 1-13. Contention by standings entering each week (no tiebreakers):
out/longshot = 2+ games behind the last playoff seed. Weeks 14-17 (fantasy playoffs), missed-game rate:
alive healthy 6.2% (1,263 games) / alive nagged 12.4% (548); out/longshot healthy 11.4% (590) / nagged 17.7% (282).
Being out of the race adds about 5 points for healthy and nagged stars alike (nagged +5.3, 90% CI -1 to +12; healthy +5.2,
CI +2 to +8; extra for nagged +0.1, CI -7 to +7). Snap share when they play barely moves (-1 to -3 pts).
Final week is different (out/longshot nagged 34% missed) but it is outside the fantasy playoffs.
NOT ADOPTED, NOT RUN THROUGH THE RULE-5 TEST: the effect is about 0.05 games a week for a third of teams in 3 weeks, roughly
1 PPG per week for an 18-PPG star, far too small to move the season-wide miss 2%. Use as a tiebreaker note only.

### Dec 1 2026: heavier consensus weight on big gaps, and a TE cut (scripts/study_gap_blend_te.py) - NOT ADOPTED
Asked after week 12 (model lost 10 of 11 calls 3+ points off FantasyPros; TEs ran high weeks 9-12). Test set: the
consensus-miss study rebuilt from 2020 (FantasyPros weekly history starts 2020) through 2026 week 12, weeks 5-17, Burbs,
RB/WR/TE in the fantasy-relevant pool with a weekly ECR: 10,078 player-weeks (2020 1,453; 2021 1,542; 2022 1,543;
2023 1,524; 2024 1,532; 2025 1,534; 2026 950). Consensus = FantasyPros order on the model's point scale, as in production.
Baseline = production split blend. Leave-one-season-out.
- Heavier weight when the model is 2-4+ points BELOW consensus (above is already 100% consensus): RB -0.13%, WR +0.01%,
  TE -0.02%, all -0.07%. Fixed rule (3+ points, 100% consensus): -0.09%. On the 475 big "model low" calls the model was
  closer 48% of the time (season range 38-60%): a coin flip, so deferring gains nothing. Weeks 11-12 (11 of 27) was a small sample.
- TE cut: the blended TE number was LOW in 2020-2025 (pred - actual -0.5 to -1.7 a game) and HIGH only in 2026 (+0.9; consensus
  +1.4 too), median error +0.1. Fixed shift +0.14%, scale 0.00%, in-season running bias +0.2% to +2.9%. 2026's TE dip is
  league-wide and hits the experts as well; it is not a stable model bias.

## Dec 1 2026: expert review weeks 11-12 and history tests (docs/expert_vs_model_2026wk11_12.md)
Rejected (2020-26 LOSO vs the live blend, RB/WR/TE): few-games consensus weight -0.07%, FantasyPros expert spread (sd) -0.03%,
up/down weight refit -0.19%, Vegas on top of blend -0.08%, last-3 form -0.03%. All signals combined (median regression) -0.85%,
better in 7/7 seasons: re-test in the January rerun. Per-source weights (FBG/RotoBaller/Yahoo) need 6+ weeks of saved files.

## Dec 6 2026: game-day weather (scripts/study_weather.py) - SHOWN AS A COLUMN, NOT IN Wk Proj (under rule 5)
Asked by Scott ("Lawrence has real bad weather, pls add weather checks to your rankings"). 2006-2025, weeks 5-17, Burbs
scoring, 50,815 player-weeks (QB/RB/WR/TE with 3+ games and 6+ PPG so far, kickers with 3+ games); 37,323 outdoors.
Weather per game: nflverse schedule wind / temp, else parsed from the play-by-play weather text; rain / snow from that text.
Observed game weather, not forecasts (a forecast is noisier, so live effects are if anything smaller).
Baseline = the model's weekly projection rebuilt the study_weekly_long.py way (PPG so far + matchup + Vegas; QBs the
calibrated QB_CAL formula) with a fitted constant, so weather is measured against calm / indoor games beyond the line.
Leave-one-season-out, production rule (variant C: wind 10-14, wind 15+, rain or snow, 25F or colder; terms kept only at |t| >= 2):
| Pos | Kept effects (share of projection) | Miss, all games | Miss, weather games | Seasons better |
|---|---|---|---|---|
| QB | wind 15+ -8.1%, rain/snow -5.9% | -0.15% | -0.97% (n=1,160) | 15/20 |
| RB | none | 0.00% | 0.00% | - |
| WR | wind 10-14 -3.6%, wind 15+ -6.7%, rain/snow -4.3% | -0.02% | -0.85% (n=2,980) | 11/20 |
| TE | wind 15+ -6.8%, rain/snow -11.8% | -0.11% | -2.38% (n=956) | 15/20 |
| K | wind 15+ -8.9%, rain/snow -8.1% | -0.15% | -1.77% (n=1,215) | 14/20 |
2018-2025 test seasons: same picture (QB 7/8 seasons better, K 7/8, TE 6/8, WR 3/8). 2025 held out: QB -0.13%, WR +0.03%,
TE -0.15%, K -0.19% overall. Raw wind 15+ vs calm before any model: QB 0.88 vs 0.98 of projection, WR 0.88 vs 0.95, K 0.89 vs 0.98.
Cold alone (<=25F) did not hold up once wind and precipitation were in. Defenses not studied.
Verdict: real, consistent effects, but each touches few games and weekly noise is large, so the miss drops well under 2%.
Under rule 5, but Scott chose on Dec 6 2026 to fold it into Wk Proj anyway (weather.WEATHER_IN_PROJ = True, approved
exception). Weather Adj (the weather part of Wk Proj) + Weather (forecast, source, fetch time) in the weekly file and the
preflight WEATHER line. Re-test in the January rerun with forecasts saved during the season.
Live sources: ESPN game summary (AccuWeather: temp, gusts, chance of precipitation, conditions; no sustained wind),
Open-Meteo (sustained wind; blocked in the current cloud environment), manual entries data/input/weather_manual_2026.csv.

## Dec 6 2026: teammates out - lead RB, top WRs, top TE, starting OL / LT (scripts/study_teammate_out.py) - IN Wk Proj (Scott's rule 5 exception, Dec 6)
Asked by Scott for Jacksonville week 13 ("their starting rb is out, parker washington is out and i think they lost their
starting left tackle. Can the model look at all that going into rankings"). Pre-registered in the script docstring.
2006-2025 weeks 5-17 (OL and LT 2013-2025: snap counts / depth charts), Burbs scoring, 43,351 player-weeks (QB/RB/WR/TE,
3+ games, 6+ PPG so far). Same baseline as the weather study (PPG so far + matchup + Vegas, QBs on QB_CAL, fitted constant),
so effects are BEYOND the betting line, which already moves for big absences. Starters decided from earlier games, fresh
absences only (2+ of the team's last 3 games). Combinations the model already covers (backup at the same position,
other WRs when the WR1 sits) were left out. Full output: docs/results/teammate_out_study_2026-12-06.txt.
Full-sample effects (share of projection, +/- se):
| Target | RB1 out | WR1 out | WR2 out | TE1 out | 1 OL out | 2+ OL out | LT out |
|---|---|---|---|---|---|---|---|
| QB | +2.0 +/-1.9 | -2.6 +/-2.5 | +0.8 +/-2.1 | +2.1 +/-2.2 | +5.9 +/-1.4 | +2.7 +/-2.7 | -4.0 +/-2.5 |
| RB | (fill-in) | -1.6 +/-2.3 | +2.6 +/-2.0 | +0.4 +/-2.1 | -3.5 +/-1.4 | -8.1 +/-2.6 | +5.4 +/-2.5 |
| WR | -1.7 +/-1.5 | (WR bump) | +7.9 +/-1.9 | +3.6 +/-1.7 | +0.5 +/-1.1 | -5.4 +/-2.2 | -4.6 +/-2.0 |
| TE | +2.0 +/-2.8 | +7.2 +/-3.4 | -3.2 +/-3.0 | (fill-in) | +6.1 +/-2.0 | +3.2 +/-4.0 | -7.8 +/-3.7 |
Leave-one-season-out, production rule (terms with |t| >= 2), mean miss: QB -0.11% all / -0.09% affected games (12/20 seasons
better), RB +0.03% / -0.21%, WR -0.04% / -0.07%, TE +0.03% / +0.58% (worse). 2018-2025: QB -0.13%, RB -0.15%, WR -0.19%,
TE +0.21%. 2025 held out: QB -0.33%, RB -0.56%, WR -0.43%, TE +0.25%.
POST HOC (added after seeing the above, so weaker evidence): keep only |t| >= 2 terms with the expected sign (a lineman out
never helps). QB: nothing survives. RB: 2+ OL out -5.5%. WR: WR2 out +7.9%, TE1 out +3.6%, 2+ OL out -5.7%, LT out -4.3%.
TE: WR1 out +7.9% (the model already gives the TE1 +0.9). These are the numbers shown in Lineup Out Adj (lineup.EFFECT).
Verdict: missing pass catchers and linemen do NOT lower QB scoring beyond what the betting line already prices; the
"1 OL out" QB +5.9% and RB "LT out" +5.4% have the wrong sign and are treated as noise. Effects on WRs are real-looking but
cut the miss by under 0.3%: under rule 5. Scott chose on Dec 6 2026 to add it to Wk Proj anyway (lineup.LINEUP_IN_PROJ = True,
approved exception, like weather). The weekly file shows Lineup Out (who is out,
with the left tackle named from depth charts) and Lineup Out Adj, and the preflight prints a LINEUP line with live
statuses (NFL report via nflverse + Sleeper). Re-test in the January rerun. Not tested: Questionable linemen, interior
OL vs tackles separately, pass-blocking quality of the backup, the opposing pass rush.

## Dec 7 2026: multi-expert blend in Wk Proj (scripts/study_multi_expert.py) - ADOPTED (Scott's ask)
FantasyPros + Footballguys + Yahoo + RotoBaller, each on the model's scale, equal weights (accuracy weights never won held out);
model 0% when above the expert average, 25% when below. Weeks 11-13 2026, 552 Burbs player-weeks, each week held out:
model 5.35, old FP blend 5.26, new 5.23 (-2.1% vs model, -0.5% vs old blend); -1.2% vs FantasyPros, -1.4% vs Footballguys,
-0.9% vs RotoBaller on their players, +0.3% vs Yahoo (tie). Hard caps and per-position weights added nothing.
Regrade as weeks come in. Write-up: docs/results/multi_expert_blend_2026-12-07.md.

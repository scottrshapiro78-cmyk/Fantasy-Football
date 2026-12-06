# Experts vs the model, weeks 11-12 2026, and every fix tested (Dec 1 2026)

Verdict: the blend the model already uses is tied with the best expert sources over these two weeks (5.22 vs 5.21 average miss). None of the 6 new fixes tested on 2020-26 history clears the 2% bar. The best, a combined median regression, gains 0.85% and is better in all 7 seasons, so it's worth re-testing in January but not adopting. Nothing changes in the live model.

## Data
- Same set as the expert scorecard: Burbs scoring, the frozen Sunday snapshot, players who played with a model projection of 5+. Actuals from nflverse, pulled Dec 1.
- 352 player-weeks that FantasyPros, Footballguys and RotoBaller all cover (158 in week 11, 194 in week 12). Yahoo covers 233 of them.
- Files: fbg_weekly_2026wk11/12_*_burbs.csv, rotoballer_weekly_ppr_2026wk11/12.csv, yahoo_weekly_2026wk11/12_burbs.csv (Friday pulls), and FantasyPros = the ECR order on the model's scale (the same number the live blend uses).
- Scales: Footballguys and Yahoo are Burbs-scored. RotoBaller is full PPR in whole points (Burbs is full PPR with 4-point passing TDs, so it is close). FantasyPros is a rank put on the model's scale. Bias is shown below so differences in scale are visible.
- Sample warning: two weeks is too few to prove anything. Every pattern below was re-tested on 2020-26 FantasyPros history (10,078 RB/WR/TE player-weeks) before it was believed.

## 1. Who was best, weeks 11-12 (average miss, same 352 players)
| Pos | n | Model | Live blend | FantasyPros | Footballguys | RotoBaller | Expert avg | Model+expert 50/50 |
|---|---|---|---|---|---|---|---|---|
| QB | 53 | 5.83 | 5.79 | 5.79 | 5.77 | 5.80 | 5.74 | 5.73 |
| RB | 92 | 6.16 | 5.92 | 5.97 | 5.96 | 5.86 | 5.87 | 5.98 |
| WR | 148 | 5.05 | 5.04 | 5.09 | 5.02 | 5.14 | 5.05 | 5.03 |
| TE | 59 | 4.06 | 4.03 | 4.15 | 4.13 | 4.13 | 4.10 | 4.03 |
| All | 352 | 5.29 | 5.22 | 5.27 | 5.23 | 5.26 | 5.21 | 5.22 |

By week: week 11 the model alone (4.82) tied the experts (4.84) and the blend won (4.72); week 12 all experts won (5.49-5.62 vs 5.68).
Yahoo (233 players it covers): Yahoo 6.12 at RB and 6.14 at QB was the best of any source on that subset (model 6.46 and 6.52). Two weeks, so this is a hint, not a finding.

Start/sit pairs (same position, same week, which of two scores more), percent right: model 65.6, blend 66.0, FantasyPros 65.9, Footballguys 66.7, RotoBaller 67.5. QB 53.9 (model) vs 56-58 (experts); RB 70.6 vs 72.6-75.2; WR and TE about even (model best at TE, 66.8).

Bias (projection minus actual): every source was low on RBs (model -1.6, experts -1.1 to -1.7) and high on TEs (model +1.0, experts +0.5 to +0.9). RotoBaller is high on QBs (+2.2), which suggests it values passing TDs above 4 points.

## 2. Strengths and weaknesses
**Strengths (model as good as or better than experts)**
- TE: best single source over both weeks (4.06, and the best start/sit order).
- WR, when the model is LOWER than experts by 1.5+ points: model closer 65% (20 cases). The live blend already keeps 60% of the model there.
- Players the model has an injury-teammate adjustment for (51 cases): model 4.41 vs experts 4.48.
- Mid-season regulars (7-8 games played): model closer 67%.

**Weaknesses (experts better)**
- RB overall: 6.16 vs 5.87, with most of the gap on big disagreements.
- Big gaps of 3+ points either way (25 cases): model closer only 38% when low and 11% when high. RB "model high" by 1.5+: 19% (16 cases). The live blend already uses 100% consensus when the model is above it.
- New starters, backups and players with few games (6 or fewer before the week): model closer 38-45%. The largest losses: Jonah Coleman, Joe Milton, Tommy DeVito, Ollie Gordon, Deshaun Watson, Tank Dell, Adonai Mitchell, Jordan Mason. Each was a role change the box score hadn't caught yet.
- QB start/sit order (54% vs 56-58%).

## 3. Do the weeks 11-12 patterns hold up on 2020-26? (model closer than FantasyPros, RB/WR/TE)
| Games played before the week | Model high | Model low |
|---|---|---|
| 0-3 | 46% (261) | 50% (204) |
| 4-6 | 41% (1,365) | 51% (1,482) |
| 7-8 | 38% (842) | 51% (901) |
| 9+ | 42% (1,885) | 51% (1,906) |

- "Few games = trust experts" doesn't hold up. On history, the model low on a player with few games is a coin flip (50-51%), and that is how the blend already treats it. Weeks 11-12 were a run of role changes, not a lasting edge.
- "Model high = defer" holds up in every group (38-46%), and the blend already defers 100% there.
- Expert disagreement (FantasyPros' own spread among experts, sd relative to rank) doesn't predict who wins: 36-44% for "model high" and 50-52% for "model low" in every quintile.
- Gap size: model low is 47-53% at every size for RB/WR (TE 3+ low: 40%, 30 cases). Model high is 37-44% from +0.5 up.

## 4. Fixes tested on 2020-26 (leave-one-season-out, change in average miss vs the live blend)
| Test | RB | WR | TE | All | Seasons better (All) |
|---|---|---|---|---|---|
| T1 Few games: more consensus weight when 6 or fewer games | -0.06% | +0.01% | -0.56% | -0.07% | 4/7 |
| T2 Expert spread: weight by how much experts agree | -0.15% | 0.00% | -0.09% | -0.03% | 5/7 |
| T3 Refit the up/down blend weights per position | -0.31% | +0.03% | -0.15% | -0.19% | 6/7 |
| T4 Vegas implied total on top of the blend | +0.02% | -0.06% | -0.32% | -0.08% | 5/7 |
| T5 Last-3 form on top of the blend | +0.07% | -0.04% | +0.03% | -0.03% | 3/7 |
| T6 All of these at once (median regression) | -0.55% | -0.99% | -0.10% | -0.85% | 7/7 |
| T6a Recalibration only (slope and intercept on the blend) | +0.03% | -0.63% | -0.07% | -0.27% | |

None reach 2%. T6 is the only consistent one (better in all 7 seasons). About a third of it is plain WR recalibration: the blend's WR spread is a bit too wide (fitted slope 0.89). The rest comes from gap × few games / spread interactions that are each too small to matter on their own. T3 fits "model low" weights of 0.6 for every position (live: RB 0.2, WR 0.4, TE 0.0), but the gain is only 0.2%.

Not testable yet:
- Per-source weights (Footballguys, RotoBaller, Yahoo): there are only 2 weeks of those files, and history exists only for FantasyPros.
- Stacking: this is a lineup-correlation question, not a projection-miss question, and the player-level miss can't measure it.

## 5. What this means for beating the experts
- The blend is already doing the main job. It takes the expert side where the experts are reliably better (model high, 38-46% on history) and keeps the model where it's a coin flip (model low). That's why it tied the expert average over these two weeks.
- What's left is mostly noise: TDs (~31% of the miss) and teams far off their Vegas totals (~30%). History shows no rule for "when experts win" that cuts the miss by 2%.
- The one real edge experts have is role changes they hear about before the box score shows them (Coleman, Milton, DeVito, Gordon, Mason, Dell). Box-score proxies can't catch it: few games, depth chart and last-3 form all fail (here and in the Nov 27 role study). In practice: when you have a news-driven role change (named starter, starter ahead out), go with the expert number. The blend can't see this from history.
- Practical rule for start/sit: when the model is 2+ points ABOVE all three experts, use the expert number. When it's below, either is fine; at TE and WR the model is slightly better.

## 6. Next steps
1. January rerun on the full 2026 season: re-test T6 (combined signals) and the T3 weights with 17 weeks of 2026. Adopt only if they reach 2%.
2. Keep saving the paid expert files every week (FBG, RotoBaller, Yahoo, FantasyPros ECR with sd). With 6+ weeks, test per-source weights (Yahoo at RB/QB in particular) and an expert-average blend in place of FantasyPros alone.
3. Ask for one more file each week if it's easy: Yahoo's QB/RB projections for all players, not just rostered ones (Yahoo covers only 233 of 352).

Code: scripts/study_expert_tendencies.py (weeks 11-12 table), scripts/study_expert_signals.py (history tests).
Caveat: ros_fit was refit through 2026 week 12 for this run (small look-ahead for 2026 rows, same as the earlier studies).

# Multi-expert blend: FantasyPros + Footballguys + Yahoo + RotoBaller in Wk Proj (Dec 7 2026)

Question (Scott): how many more weeks until the rankings he uploads make the model better?
Answer: none. They go into Wk Proj from the week 14 build. Waiting for more weeks would not have told us much more: with
3 weeks the gaps between sources are about 1-2%, and the data said "average the experts equally" every time.

## Data
- NFL weeks 11, 12, 13 of 2026, Burbs scoring, frozen Saturday model snapshots (data/tracking), actuals from nflverse
  (Dec 7; DAL @ SEA Monday night not played yet, so those players are left out of week 13).
- Same player set as the scorecards: QB/RB/WR/TE who played and had a model projection of 5+: 552 player-weeks (174 / 207 / 171).
- Sources: FantasyPros Friday consensus (dynastyprocess copy), Footballguys weekly (Scott's Burbs-scored files), Yahoo league
  projections (Scott's Burbs page; covers 64-78% of the set, mostly rostered players), RotoBaller (wk11-12 PPR list, wk13 position pages).
- Every source is put on the model's point scale: its order within the position, the model's sorted numbers for the players it covers.
  (Footballguys and Yahoo in their own points were also tested: overall the same, 5.22 vs 5.23.)
- Every fitted setting was chosen on two weeks and graded on the third (each week held out once).

## What was fitted, and what the data picked
- Expert weights by graded accuracy (1/miss squared, per position, shrunk toward equal): held out, the fit picked fully
  equal weights in 5 of 6 tries. Accuracy differences between the four experts over 3 weeks are noise.
- Model weight: 0 when the model is above the expert average (model 2+ above was closer only 41% of the time, 56 cases);
  25% when it is below (model 2+ below was closer 52%, 40 cases). Two of three held-out fits picked exactly this.
- A hard cap (model at most X points over the experts) added nothing once the model defers fully when above.
- Per-position settings overfit (5.28 held out vs 5.25 for one setting).

## Result (average miss per player, points; lower is better)
| | QB | RB | WR | TE | All (552) | wk11 | wk12 | wk13 |
|---|---|---|---|---|---|---|---|---|
| Model only | 6.23 | 5.57 | 5.43 | 4.09 | 5.35 | 4.82 | 5.70 | 5.46 |
| Old live blend (model + FantasyPros) | 6.31 | 5.23 | 5.38 | 4.10 | 5.26 | 4.76 | 5.59 | 5.36 |
| **New: 4 experts equal, model 25% only when below** | 6.12 | 5.25 | 5.35 | 4.16 | **5.23** | 4.84 | 5.51 | 5.30 |
| Held-out fitted version (weights refit each fold) | 6.18 | 5.24 | 5.39 | 4.13 | 5.25 | 4.84 | 5.54 | 5.31 |

Against each expert on the players that expert covers (90% range from resampling players):
| Expert | n | Expert miss | New blend | Change |
|---|---|---|---|---|
| FantasyPros | 515 | 5.26 | 5.20 | -1.2% (-0.11 to -0.02 pts) |
| Footballguys | 537 | 5.30 | 5.22 | -1.4% (-0.13 to -0.01) |
| RotoBaller | 529 | 5.30 | 5.25 | -0.9% (-0.11 to +0.01) |
| Yahoo (model scale) | 379 | 5.62 | 5.64 | +0.3% (-0.05 to +0.09) |
| Yahoo (own points) | 379 | 5.59 | 5.64 | +0.9% (-0.04 to +0.15) |

In plain terms: -2.1% vs the model alone, -0.5% vs the old FantasyPros blend, better than FantasyPros, Footballguys and
RotoBaller on their own players, level with Yahoo on Yahoo's (Yahoo's file is grabbed Sunday morning, after inactives, which
the others are not). About 0.1 point per player per week; across a 9-man lineup about 1 point a week of miss.
QB improves most (6.31 -> 6.12: the old QB blend copied FantasyPros alone). TE is 0.06 worse than the model (98 players, noise).

## Shipped (src/ffmodel/expert.py multi_blend, scripts/build_weekly.py)
- Weekly build reads inputs/expert/ for the NFL week: fbg_weekly_<season>wk<N>_{qb,rb,wr,te}_<league>.csv,
  yahoo_weekly_<season>wk<N>_<league>.csv, rotoballer_weekly_{qb,rb,wr,te}_rank_<season>wk<N>.csv (else rotoballer_weekly_ppr).
  CBS uses the Burbs Footballguys / Yahoo order when there is no CBS file (order only, CBS scale).
- A file whose opponents don't match this week's schedule (under 80% of checkable rows) is skipped and the build says so.
- With fewer than 2 sources (Tuesday build, before Scott's files) the old FantasyPros-only blend runs.
- New columns: Experts (count) and one "(model scale)" column per source; Consensus is now the expert average.
- weekly_refresh fingerprints the week's expert files, so a new upload triggers a rebuild.
- Not in ROS (no pasted ROS files most weeks). Kickers and defenses unchanged.

## Caveats
- 3 weeks, 552 player-weeks. The ±0.1 differences are near the noise. Regrade weekly with scripts/study_multi_expert.py 11 12 13 14 ...
- Under rule 5's 2% bar against the old live blend (-0.5%); 2.1% against the model alone. Shipped at Scott's request (Dec 7).
- Code: scripts/study_multi_expert.py (study), tests/test_multi_expert.py.

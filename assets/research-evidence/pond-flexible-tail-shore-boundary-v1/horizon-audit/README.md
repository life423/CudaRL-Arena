# Does a longer shoreline penalty warn earlier?

We replayed motor 88 and the three-depth chooser at update 128 on its 24 fixed tangential shoreline starts. Each 0.8 s decision received one constant-curvature forecast out to 24 s. The projections use measured center-of-mass travel and the conservative swept whole-body envelope. We scored this same forecast at 12, 20, and 24 s using a hypothetical cost per second of `0.10 * max(0, 1 - time_to_loss / horizon)`. There is no bonus for staying near the boundary.

| Hypothetical horizon | Warned before a stop within 12 s | Warned on decisions followed by 24 clear seconds | Warned on close decisions followed by 24 clear seconds | Mean cost/s on those close decisions |
|---:|---:|---:|---:|---:|
| 12 s | 18/27 | 115/3,510 (3.28%) | 69/139 | 0.04544 |
| 20 s | 18/27 | 169/3,510 (4.81%) | 69/139 | 0.04712 |
| 24 s | 18/27 | 432/3,510 (12.31%) | 69/139 | 0.04754 |

“Close” means a positive certified whole-body gap of at most 20 mm. Every decision appeared in the same outcome category at all horizons. The six stopped swimmers all stopped before 5 s, so none of the decisions was 12–24 s before a stop. Another 522 decisions had under 24 s of observation remaining on a completed swim and were excluded from the safe group. There were 4,059 observations across 24 swimmers, including matched phases at three depths. The missed decision instants were phase 8 north-negative at 2.4 s and phase 9 north-positive at 0.8 and 3.2 s, at every depth.

On the successful 80 mm east-bank tangent, all ten decisions from 0.8 through 8.0 s were within 20 mm. At 0.8 s the forecast loss time was 5.5 s. Increasing the horizon raised cost/s from 0.05417 to 0.07250 to 0.07708 for that same instant. At 2.4 s (13.65 mm gap) the forecast was clear through 24 s and every cost was zero. At 5.6 s (2.85 mm gap) all horizons charged 0.10/s. The swimmer completed 180 s. See all ten observations in `east-safe-segment.csv`.

Longer horizons added warnings in water where the existing chooser kept swimming, and detected no additional imminent stop on these starts. This can create stronger incentives against useful approaches. Real subsequent choices and tail motion can legitimately avert a forecast loss. These trajectories measure the association with realized outcomes; they cannot establish what would have happened under a held maneuver or how changing the reward would affect a trained policy.

`extra-columns.diff` specifies the isolated addition to the existing reward-audit logger. It asks the native 24-second forecast for the first 0.5-second interval with projected clearance loss. A value of 24 represents the horizon without a predicted loss. The same earlier pose and prior course produce all three costs. `decisions.csv` records each observation, native outcome, integer-substep-derived time remaining and all three costs. Each 12 s cost matched the prior audit within 0.0000001. `replay.json` identifies the diagnostic executable and input hashes and native work. All 24 cases reproduced their archived outcome, accepted substeps, clearance minimum, stall and mean speed. The separate diagnostic ran zero optimizer updates.

## Independent outward motion

The older `pond-shoreline-warning-v1` archive contains full native captures at three points on each of 12 moving outward approaches at 80 mm. These capture times came from the old straight forecast crossing 24, 20 and 12 s. We loaded every capture once, verified its native checksum, and matched its control time, measured COM speed and straight transport estimate to its archived physically simulated branch. We scored that state's 24 s measured-curvature projection at all three horizons against the branch that continued at the same requested speed and zero requested turn rate. Unlike the tangential test, this held-command archive includes approaches with more than 12 s until a clearance stop.

| Native outcome from capture | Observations | Warning at 12 s | Warning at 20 s | Warning at 24 s |
|---|---:|---:|---:|---:|
| Clearance stop within 12 s | 11 | 9 | 10 | 10 |
| Clearance stop after 12 s and within 24 s | 24 | 1 | 9 | 21 |
| At least 24 s of clear travel | 1 | 0 | 0 | 0 |

Each row represents correlated observations from deliberately outward-moving approaches. All 12 underlying paths eventually stopped. This sample therefore illustrates the lead time available on a sustained outward path; the tangential chooser sample supplies the comparison on successful paths. Neither sample determines an optimal PPO penalty horizon. `outward-snapshots.cpp` reads the original captures using the native forecast and `outward-snapshots.csv` records hashes, cue coordinates in time, forecasts and actual outcomes. This second check used zero new physics steps or optimizer updates.

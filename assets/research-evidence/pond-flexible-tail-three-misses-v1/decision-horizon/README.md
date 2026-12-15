# Shoreline decisions, forecast horizon, and false alarms

The current forecast remains the default. Motor 88 and the archived diagnostic chooser supplied the frozen motion and initial state. The experiment wrote only offline evidence and instrumentation. No PPO, Godot edits, or forecast substitutions were installed.

## Distance and horizon at the decision

We replayed each of the three original missed commands until its previously recorded first rejected substep. Working backward by chooser decisions (0.8 s), we forked all 15 held requests and the 12 distinct turn-then-straight pulses from identical complete states. A demonstrated escape had to finish 24 s without a guard stop, with at least 6 mm/s average horizontal COM travel, estimated from consecutive 0.8 s displacements. Each pulse turned for the first interval only. These are test commands, not choices forced into the runtime. We tested every later decision, totaling 702 distinct continuations across 26 decision states. A more complex multi-request sequence could still succeed later.

| Case | Latest tested moving escape after original fork | Whole-body clearance | Actual speed | Distance traveled on original course before stop | Time until original stop | Shortest baseline grid horizon warning on original request | Moving 24 s escapes |
|---|---:|---:|---:|---:|---:|---:|---:|
| 72 mm departure | 17.6 s | 49.44 mm | 12.19 mm/s | 75.44 mm | 5.988 s | 6.4 s | 1/27 |
| 80 mm departure | 16.8 s | 49.54 mm | 9.80 mm/s | 68.32 mm | 6.791 s | 7.2 s | 3/27 |
| 80 mm parallel | 16.0 s | 5.76 mm | 9.70 mm/s | 64.52 mm | 6.891 s | 7.2 s | 6/27 |

Clearance is the qualified three-dimensional margin to the submerged terrain. Travel distance is the horizontal arc length of the original COM trajectory from the decision, not the clearance. The baseline was recomputed with information available at each decision. Its projected endpoint at the original stop was off by 3.65, 2.67 and 0.30 mm, respectively. This differs from extrapolating the stale original fork's path for nearly 24 seconds. Using the first warning horizons above, the forecast caught 4/4, 8/9 and 16/16 stops due within those horizons. It warned on 0/23, 0/18 and 0/11 alternatives that survived the respective horizons. All ten demonstrated 24 s escape branches remained unflagged at those shorter horizons. These three selected cases establish decision usefulness but cannot determine a universal horizon or a fixed shoreline setback.

## Grid-only check

At the three original forks we kept the 24 s forecast path and frozen shape intact and interpolated between forecast waypoints. Sampling strides were 800, 400, 200, 100, 50, 10 and 1.25 ms. We scored both the forecast's normal map nomination followed by a qualified check and an exhaustive qualified check at every sample. Both methods recovered 0/3 at every spacing. The exhaustive minima at 1.25 ms were +0.0002643, +1.3616344 and +0.0000179 mm. Positive values stayed above the unrounded threshold. This tests evaluation density only, not changing the trajectory integrator. The previously cited 0.491 s was from the last safe forecast-grid sample to the parallel case's physical rejection. The native simulator also recorded safe poses within that interval.

## False alarms, separately

On the prior 409 safe branches, the offline measured-path oracle cleared 6/6 baseline alarms and added zero. On the fresh 420 safe branches, it cleared 12/13 and added zero. As a causal comparator we reused the existing turn-persistence model (model 2) to project COM from the decision-time velocity, measured turning rate, heading error, response constants and assumed command. Only its predicted COM was used; the baseline body angles, posture, nomination and qualification were retained. It used no measured future poses and was not fitted on these swims.

The causal path cleared 3/6 prior alarms and introduced 1 (6 to 4 total), and cleared 4/13 fresh alarms and introduced 1 (13 to 10 total). It therefore realizes some of the false-alarm reduction. As a separate safety check, it lost nine baseline catches on each set and gained only two prior and three fresh. Overall stop catches fell from 557/563 to 550/563 prior and from 549/552 to 543/552 fresh. No change is justified.

## Evidence

Decision and horizon results are in `decision-results.csv`; paired safe-pass and stop counts are in `false-alarm-results.csv`. Native inputs were hash-checked before and after each runner stage. Folders `prefix`, `fork`, `rank`, `grid`, and `causal` contain per-command outputs and execution receipts. The causal score matched each baseline prediction against the existing 1,944 archived outcomes by unique branch key. The initial diagnostic launcher attempted a request before the archived world's first decision boundary and was rejected. It was corrected to advance the native held request to the exact original fork; only verified replay prefixes contributed to reported counts. All completed batches ran under a 20 s process watchdog. Work stopped at this report.


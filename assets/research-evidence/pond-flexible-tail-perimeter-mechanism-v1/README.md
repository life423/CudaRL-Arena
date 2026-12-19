# Frozen 80 mm close-shore swim

The 120 s reference remains a successful moving shoreline pass. This diagnostic restored the full 2.4 s world snapshot and reproduced the reference with motor 88 and the one-step chooser. The two forecast branches each ran 24 s under their own command assumptions. Twelve speed branches each changed one 0.8 s request, then used greedy inference through 120 s. All finished. Native replay took 4.39 s excluding compilation, plotting and file verification. Protected checkpoint and app input hashes matched before and after.

![Clearance and speed from the native replays](replay-diagnostics.png)

## Forecasts

In forecast.csv, horizon is seconds after the fork. predicted_mm and observed_mm use the same native qualified envelope query at each endpoint. interval_bound_mm is the protective lower bound accumulated across actual native physics substeps in that interval. At horizon zero the clearance columns are initialized to the starting qualified bound, including the map field. Subsequent map_mm values use the raster selector. selected marks the single raster-nominated pose. reported_raw_mm is the forecast before observation normalization. Speed columns are the forecast integration midpoint and the measured endpoint, respectively. The two course changes are relative to incoming motor feedback. Shape substitutions are diagnostic geometry queries.

| Start | Assumed commands at 12 mm/s | First negative forecast endpoint | Native at that endpoint | Forecast bottleneck and decomposition |
|---|---|---:|---:|---|
| 79.2 s | −8°/s for 0.8 s, then hold the latched heading | +2.4 s, −10.44 mm | +15.47 mm | At +2.4 s the COM error was 3.15 mm. Native bounds were +17.81 mm with the actual body at the predicted COM and −13.06 mm with the forecast body at the actual COM. A sampled point on the forecast protective sphere lay 0.64 mm below the bed. |
| 80.8 s | Continue +4°/s for 24 s | +16 s, −8.47 mm | +55.15 mm | At +24 s the COM error was 219.46 mm. The native bounds were −82.47 mm with the actual body at the predicted COM and +68.00 mm with the forecast body at the actual COM. A sampled point on the predicted protective sphere lay 79.26 mm below the bed. |

The first warning is dominated by projecting the initial articulated shape rotated with the forecast course. The two components of that pose error (body angle and articulation) were not isolated. The second warning is dominated by the projected COM route. Its fitted rate response came from one canonical starting condition. It predicted +1.34° of course change by +1.6 s as the actual travel direction changed −4.71°. Both forecasts reached a protective envelope position with sampled overlap on the projected path. The magnitude of the negative certified lower bound does not measure penetration. Both physical command-matched paths retained a positive guard through every substep.

## Slowdown and PPO credit

speed.csv records half-second rolling COM speed and the motor's separate feedback speed every 80 ms. stall_counter uses the latter. The comparisons below use the original half-second COM definition and the 20 ms measurement in the archived fork tables to report duration. These measures can differ.

| At 72 s | Longest rolling speed below 6 mm/s | Mean remaining path speed | Useful near-bank travel |
|---|---:|---:|---:|
| 12 mm/s, −8°/s, original | 3.68 s | 12.23 mm/s | 113.3 mm |
| 8 mm/s, −8°/s | 3.76 s | 11.95 mm/s | 112.3 mm |
| 12 mm/s, +8°/s | 3.04 s | 12.18 mm/s | 117.0 mm |
| 8 mm/s, +8°/s | 0.18 s | 12.99 mm/s | 123.0 mm |

The original maintained a 12 mm/s request. Its rate changed from −8 to −4 at 80 s, +4 at 80.8 s, and +8 at 81.6 s. Even with that final request held steady, speed first fell and then recovered. The alternative at 72 s changed the subsequent greedy decisions and their timing. Its minimum sampled speed was 5.96 mm/s against 4.58 in the original. All eight single-request branches tested at 80.8 and 81.6 s still dipped below 4.7 mm/s.

credit-comparison.csv reconstructs first-action unnormalized GAE and earned discounted reward from the previous two sets of 16 paired stochastic continuations. Gamma is .994, lambda is .98, there are 24 chooser decisions, and matched random draws resume after the first action. Approximate paired t intervals describe these seeds from this state. At 72 s, alternative minus original averaged +0.212 earned return and +0.080 GAE. The trace-weighted earned-reward contribution to the GAE difference was +0.144 and the critic contribution −0.064. The alternative reduced stall costs in 12 pairs. At 51.2 s the earlier alternative had a better greedy speed history but five sampled continuations stopped against zero for the original. Neither pair is an observed optimizer update. This evidence cannot establish a critic or reward defect.

## Reproduction

From the minimal-foundation worktree, run tools/pond-flexible-tail-chooser/perimeter-mechanism/build.ps1 with the existing native Release configuration present. The private build adds a read-only forecast tap to a build-directory copy of the header. Run build/flexible-tail/perimeter-mechanism-v1/replay.exe with the fitted gait, motor 88, independent-speed-rate-v1/80/baseline/states/approach_ccw-c120-a14.bin, request-early-v1/data/training directory, and a fresh output directory. Exact protected file identities are in receipt.json. summarize.py reads the archived evidence, checks matched outcomes and COM positions, computes the paired statistics, and produces the figure. All simulation and inference used native C++.

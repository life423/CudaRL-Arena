# Frozen fixed-shore decision forks

The native evaluator replayed both update 128 and the separate +8 chooser from the original north-bank starts at 72, 75 and 80 mm, with the saved stroke and motor 88. All twelve failure times and all 54 original greedy choices matched the archive. Checkpoints preserve the full native state immediately before the choice. The first chooser decision was at 0.8 s. The preceding warm-up follows the original fixture.

At each state, all fifteen actions were considered. Each action was either held for 24 s, or applied for 0.8, 2.4 or 8.0 s before restoring the originating chooser for the remainder of a 40 s fork. The resulting 3,240 forks ran on the RTX 5070 in 18.53 s. Independent full CPU simulation took 61.17 s using four worker threads concurrently with the reserved fixture analysis. Zero optimizer updates ran. The interventions replace individual requests only inside the diagnostic. All subsequent movement uses the normal actuator, water and intact state.

## Last tested recoverable instant

The last available chooser decision still allowed a 40 s recovery on every fixed shoreline failure. For phase 8 that decision arrived at 4.0 s. Only action 4, requesting 6 mm/s and +8°/s, survived to the next decision. A second, different request then let the swimmer escape. The unchanged +8 chooser took over after 1.6 s and completed the next 38.4 s with zero stall ticks. Ten of the fifteen second requests worked at each depth. For phase 9, one opposite turn pulse at 3.2 s was enough. The original continuations reached the guard before another decision.

In the [full 180 s native follow-through](../witnesses/two-action-witnesses/README.md), action 4 followed by action 0 passed all three phase-8 depths with +8. The parent passed with action 4 followed by action 1 at 72 mm, 2 at 75 mm, and 1 at 80 mm. For example, parent 72's 4→0 sequence passed the 40 s diagnostic, then accumulated 858 consecutive low-speed controls during the full fixture. The original stall requirement detects this later failure.

| Latest +8 state at 80 mm | Previous / chosen | Actual instant speed | COM course rate / radius | Requests that recovered | Minimum native gap during 40 s |
|---|---|---:|---:|---|---:|
| Phase 8, 4.0 s | 12 mm/s, −8°/s | 12.39 mm/s | −4.23°/s, 158.02 mm | 6 mm/s, +8°/s then 6 mm/s, −8°/s, each for 0.8 s | 0.230 mm |
| Phase 9, 3.2 s | 8 mm/s, +8°/s | 13.97 mm/s | +8.81°/s, 81.20 mm | 8 mm/s, −8°/s for 0.8 s | 2.164 mm |

Both witnesses finished with 68.0 mm native clearance and zero stall ticks. On phase 8, repeating the original action stopped after 0.33375 s, with a +2.678 mm forecast for holding it. All 45 single-action interventions at 4.0 s failed at each depth. Sampling just those interventions would have missed recoverability for all six swimmers. On phase 9 the original action stopped after 0.68875 s, despite a +6.236 mm forecast for holding it. The source probability of repeating this sharp turn was 42.25%. The short opposite pulse that recovered had probability 0.000259%. Its −92.0 mm forecast describes a 24 s hold, whereas the swimmer only needed 0.8 s on that request.

On reserved approaches, there were also states from which the native guard was unavoidable within the 15-action interface. Starting at 126.4 s on the 80 mm CCW approach, all fifteen first actions reached the next decision. All 225 second choices then stopped by 1.43625 s from the fork. At 61.6 s on the 75 mm CCW approach, every second choice stopped by 0.97875 s. At 80.0 s on the 72 mm CCW approach, all fifteen first choices stopped by 0.7425 s. The [search summary](followup/cases.csv) marks exhausted states explicitly. The edge and depth limits leave some earlier reserved forks unresolved. The original 180 s qualification is scored separately from these 40 s interventions.

## Predictor and policy checks

Across the 405 held-action forks from +8's 27 critical states, the 24 s predictor recognized 54 of 72 truly clear continuations and 260 of 333 clearance stops. On 12 source choices it forecast clearance while holding that choice hit the native guard. Zeroing all 15 new channels changed the deterministic choice on 0/27 of the critical +8 decision rows. Some rows have the same dynamic approach across depths; they are matched cases, not independent random draws. On the parent states the same diagnostic predictor, which the parent does not receive, recognized 60/87 clear and 251/318 stopped continuations.

Distances are signed bounds from the native whole-body guard. For a stopped path the recorded minimum and duration end at the first rejected substep. The unconstrained 24-second minimum on that path is unobserved. Positive predicted versus native-stop and nonpositive predicted versus native-clear are valid classification disagreements. Numeric 24 s gap error is only meaningful for a fully observed continuing trajectory.

## Tables and definitions

- [Every critical original decision](critical-decisions.csv) includes retained target, head direction, instantaneous COM bearing, motor 88's beat-filtered COM course, physical body yaw, achieved course rotation, curvature and effective radius. Course rotation compares two beat-filtered velocity vectors sampled 0.5 s apart. Signed curvature divides that rotation in rad/s by beat-filtered speed in m/s. Effective radius is the inverse absolute curvature. Undefined rates are recorded as NaN. The original raw capture column names `half_second_mm_s` and `half_second_reliable` refer to that beat-filtered sample. The published table corrects those two column names. The branch stall counter uses the native half-second COM displacement window.
- [Every action score](policy-scores.csv) includes source logits, logits from the other frozen policy on the same exact state, and source logits with only the fifteen forecast channels zeroed. Probabilities use a stable softmax. Deployment and qualification use greedy choice.
- [Held-action prediction against native clearance](held-action-calibration.csv) compares the matched action for its stated horizon. [Single-request recoveries](latest-witnesses.csv) and [two-request recoveries](latest-two-action-witnesses.csv) report verified 40 s safe continuations finishing at ≥15 mm. The [native search edges](followup/edges.csv) contain each attempted 0.8 s choice. The [two-request follow-throughs](followup/two-actions.csv) include each second request whose first choice reached the next decision, including failures.
- [Full CPU branches](fixed-forks-cpu.csv) is authoritative. The diagnostic physical pass requires a complete horizon, positive certified clearance, at most 407 consecutive 20 ms low-speed controls after branching, mean rolling horizontal COM speed ≥6 mm/s, tilt ≤10°, and depth error ≤1 mm. The second flag also requires final clearance ≥15 mm. Neither changes the production gate. The native reward column comes from the evaluation build. It does not reproduce the complete training reward; the independent reward audit computes those terms.
- [GPU results](fixed-forks.csv), [full CPU/GPU comparisons](summary.json), [capture hashes](capture-hashes.csv), and [source/checkpoint bindings](bindings.json) preserve platform differences. Four fixed rows exceeded diagnostic endpoint or substep agreement limits, with zero physical verdict differences. The 8,880 reserved fork comparisons had 27 physical verdicts and 32 positive-end-room verdicts differ across CPU and CUDA. Use full native CPU replay for conclusions. The finite time evolution and control feedback can magnify small numerical differences; this experiment does not locate their first arithmetic source.

Source is in [the offline tool](../../../../tools/pond-shore-root-cause). The archived native capture and fork payloads use the existing checksummed checkpoint container.

## Reproduction

Build the native targets with Visual Studio 2022 x64 and CUDA 13.2. Use a fresh output file each time.

```powershell
cmake -S tools/pond-shore-root-cause -B build/shore-cause -G "Visual Studio 17 2022" -A x64
cmake --build build/shore-cause --config Release --target shore_capture shore_forks shore_forks_cpu shore_short_tree shore_pair_recovery
```

`shore_capture` takes fitted gait, motor, source chooser, native starts, original trace directory, a new output directory, owner (parent or candidate), depth in mm and the other chooser. Assemble the six generated tab-separated manifests retaining a single header. Both fork executables take manifest, gait, motor, parent actor, candidate actor and a fresh CSV path. The GPU accepts an optional timeout in seconds. The CPU requires a timeout in seconds and thread count. The fixed report used 300 s and 600 s caps respectively. Input paths and hashes are recorded in the bindings file.

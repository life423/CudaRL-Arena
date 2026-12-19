# Three missed shoreline stops: frozen offline replay

The comparison uses both complete 972-branch sets from the request-tempo study. See `branches.csv` for the original replay-file mapping; `misses.csv` links the missed branches to time-aligned traces. The production forecast and physics are in `src/rl/flexible_tail_dual_forecast.h` and `src/environment/flexible_tail_clearance.h`. All new code, binaries, logs and results for this experiment are in this directory.

Each native replay uses the archived fork, the archived frozen one-step chooser for the prefix, and motor 88 for the exact future requests assumed by the forecast. One branch supplies all four comparisons. A turn pulse lasts 0.8 s followed by straight travel at the same requested speed. Time in the trace starts at the forecast fork. Native guard <= 0 means the safety calculation rejects that pose; negative values are not measured penetration distances.

## Two different questions

1. At the actual first rejected frame, replace one measurement while keeping the other forecast components fixed. Interpolate position and wrapped yaw between production forecast samples for the frame comparison. For a numerical discrepancy, report the first native frame with >0.001 mm absolute difference between predicted and measured qualified clearance. This reporting precision has no effect on warning or stopping thresholds. The first false-safe classification is the first rejected substep for these three cases. For comparison on safe branches, use the earliest frame of minimum native motion guard across that branch. These retrospective frame probes use future measured information.
2. Would the ordinary 24 s forecast issue a different warning with access to just one measurement? Retain the original 30 samples, 0.8 s spacing, map-based nomination of the candidate closest pose, and exact native clearance check on the nominated pose. Replace one component at every available sample and allow the map to nominate a different one. Future measured poses cease at a protective stop. Any remaining grid points retain the baseline geometry. The original forecast is reconstructed and its value and warning are verified before scoring. None of these diagnostic predictions enter the chooser.

**Path** takes the measured 3D whole-body center of mass. **Orientation** rigidly rotates the initial body shape to the measured body attitude about the predicted center of mass. **Tail pose** takes the measured articulated shape expressed in the instantaneous body frame, then puts it at the predicted orientation and center of mass. Holding the whole-body center of mass fixed as articulation changes can change the offset of the head from the center of mass. The native section radii are identical in every comparison.

## Reproduce

From `.worktrees/minimal-foundation` using PowerShell:
```powershell
& ./assets/research-evidence/pond-flexible-tail-three-misses-v1/build.ps1
node assets/research-evidence/pond-flexible-tail-three-misses-v1/run.mjs
py assets/research-evidence/pond-flexible-tail-three-misses-v1/score.py
```
The build uses the archived private host-only forecast instrumentation. The runner verifies input hashes and writes one command receipt per small batch, with the actual executable, ordered arguments, environment, deadline and elapsed time. Each completed branch is atomically saved before starting the next branch. Resuming skips complete branches. The scorer matches every replay's action, pulse, outcome, accepted steps, near-shore duration and original forecast to the previous archive, verifies unique keys, and reconciles both sets against the archived counts. The comparison uses native simulation. The scorer only reads CSV.

**Results files.** `results.csv` includes warnings gained and lost on stops, false warnings gained and cleared on all safe branches, and the safe-close subset. `24s_nomination` is the regular forecast schedule. `at_critical_frame` compares against the unsubstituted geometry on the identical frame. `baseline_plus_critical_frame` describes the effect of an additional retrospective check on top of the original forecast. A close pass means a completed branch with at least two continuous seconds of useful swimming in the 20 mm band. Branches sharing a starting state are paired comparisons, not independent animals.


# Path error and whole-pose consistency on the three fresh forecast misses

The current shoreline forecast remains the default. This is an offline replay of the same three branches, with frozen motor 88 and the archived one-step diagnostic chooser. No PPO, Godot update or substitution was applied to the swimmer.

## How early the paths diverged

The table gives horizontal separation in millimetres between predicted and measured whole-body center of mass. The forecast computes positions every 0.8 s. Between those positions we used straight-line interpolation to compare with the native 1.25 ms trajectory. The first-row differences are descriptive and depend on that interpolation. The 4, 8, 12, 16 and 20 s comparisons are on actual forecast samples. The swimmers stopped before 24 s, so the final predicted positions have no measured counterpart.

| Swim | 1.25 ms | 4 s | 8 s | 12 s | 16 s | 20 s | First rejected frame |
|---|---:|---:|---:|---:|---:|---:|---:|
| 72 mm departure | 0.0037 | 4.83 | 7.14 | 8.66 | 9.55 | 9.75 | 10.44 at 23.58750 s |
| 80 mm departure | 0.0036 | 4.66 | 9.24 | 13.37 | 16.51 | 19.38 | 21.78 at 23.59125 s |
| 80 mm parallel | 0.0027 | 1.25 | 1.35 | 2.18 | 3.40 | 3.87 | 4.01 at 22.89125 s |

At rejection, the lateral components of the departure errors were 9.92 and 21.45 mm, measured perpendicular to the final forecast segment. Along that segment the forecast lagged by 3.27 and 3.79 mm. The parallel case showed 0.87 mm of lateral error and a 3.91 mm lag. These are geometric differences. They do not isolate an error in speed response, turning dynamics, or another model component by themselves.

## Consistent whole-state check

At each checked time we passed the native body state and native snapshot from the same substep directly to the production shoreline-clearance function. This preserves center of mass, orientation and all articulated spine positions together. We compared that output with the separately captured runtime protective guard. Both gave the same safe/stop classifications at every 50 ms check, first substep, and rejection. Values at archived diagnostic frames also reproduced within 0.0001 mm.

At 22.4 s in the parallel replay, the baseline projected +0.04184 mm clearance. The hybrid measured-tail-only frame gave −14.31260 mm. The complete measured pose gave +0.15131 mm, as did the native guard. The hybrid warning disappears on the physically realized state. At 22.89125 s the complete state gave −9.98090 mm and the runtime stopped; the tail-only hybrid was still positive at +0.19362 mm. The earlier hybrid warning is therefore not evidence that the actual tail was already unsafe.

For all three swims, every available complete measured pose on the original 0.8 s forecast grid was safe. Every first rejected frame fell between grid samples. The complete measured state reproduces all three stops on those frames, giving −7.03056, −6.18332 and −9.98090 mm respectively. These are protective clearance bounds. No replay was continued through a stop to manufacture future poses. Both the growing path error on the departures and the timing gap are demonstrated. These comparisons alone cannot assign the failures to one component.

## Separate false-alarm finding

From the previously completed 972-branch sets, measuring the future path removed all 6 original false alarms among 409 safe prior passes and 12 of 13 among 420 safe fresh passes. It added zero on either set. This warrants a separate held-out test of a path predictor using only information available at decision time. The retrospective oracle establishes potential benefit; a usable predictor would need independent measurement. No follow-on test was started.

## Reproduction and evidence

Run from the minimal-foundation worktree:

```powershell
& ./assets/research-evidence/pond-flexible-tail-three-misses-v1/path-growth/build.ps1
node assets/research-evidence/pond-flexible-tail-three-misses-v1/path-growth/run.mjs
py assets/research-evidence/pond-flexible-tail-three-misses-v1/path-growth/summarize.py
```

Each case directory contains the command receipt, per-substep path coordinates, and paired clearance measurements. The original branch IDs, command sequences, initial states and protected input hashes come from the parent experiment. All three runs finished within the 20-second process cap. The score and plot script reads only the resulting CSVs. See `growth.csv`, `state-check.csv`, `path-error.png` and the prior `../results.csv`.


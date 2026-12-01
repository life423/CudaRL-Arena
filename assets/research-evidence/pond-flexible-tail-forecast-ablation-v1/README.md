# Held-out shoreline forecast comparison

Body orientation alone produced 58 false warnings in 1,423 safe 24-second branches, down from 73. It retained all 458 stop warnings issued by the existing predictor and detected one additional protective stop. Eight of 467 stops remained unpredicted. Most of the improvement came from the 80 mm clockwise start. Verify this variant on additional independent starting conditions before considering adoption.

| Forecast | Safe flagged | Stops caught | Stops missed | Previously caught stops lost | Newly caught stops | Warnings in 125 successful close swims |
|---|---:|---:|---:|---:|---:|---:|
| Current | 73 | 458 | 9 | 0 | 0 | 43 |
| Body orientation | 58 | 459 | 8 | 0 | 1 | 28 |
| Turn persistence | 24 | 455 | 12 | 5 | 2 | 19 |
| Combined | 25 | 457 | 10 | 5 | 4 | 21 |

Each of five independent starting trajectories provided 14 decision states and 27 distinct command sequences per state. Every sequence was forked once in native physics; all four forecasts scored that exact branch. The held-out cases differ in starting placement and depth/direction-indexed draws within one seed family. They were excluded from predictor design. All 1,890 forecasts were available. Every physical branch either completed the window or hit the native protective clearance stop. Low positive clearance counts as safe. Branches from the same decision and swim are correlated.

The original false warnings in the separate 80 mm counterclockwise diagnosis were reproduced. The 79.2 s pulse forecast changed from −10.44 mm to +0.03 mm with body orientation alone. At 80.8 s, body-only continued to warn, whereas both variants with persistence correctly forecast safe travel. The 24 s COM position error for that held turn fell from 219.46 mm to 65.88 mm with persistence. Both persistence variants nevertheless lost five previously caught stops on held-out commands.

![Actual and forecast travel during the turn reversal](turn-reversal.png)

The [protocol](protocol.md) fixes methods and scoring. [summary.csv](summary.csv) includes per-swim and per-command-family results. The six fixture directories contain individual command windows and execution receipts with file hashes. The diagnostic directory also contains plotted trajectory coordinates and facing/course angles. Reproduction from the worktree uses the offline build and runner in tools/pond-flexible-tail-chooser/forecast-ablation, followed by analyze.py to score and plot. The executable and protocol hashes matched between diagnosis and holdout. The original physical motor, chooser, Godot inputs and optimizer checkpoint passed the protected hash checks. Zero training steps or Godot changes.

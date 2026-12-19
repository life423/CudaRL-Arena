# Two unseen update-128 stall failures

Both seeded clockwise approaches originally completed 180 s with positive clearance and exceeded the 407-control stall limit. One 0.8 s request at the latest effective sampled decision rescued each case, followed by ordinary autonomous update-128 decisions for the remainder of the 180 s.

| Depth and seed | First slow sample | First control beyond 407 | Latest verified intervention | Inherited slow controls | Original → temporary request (mm/s, °/s) | Maximum stall before → after | Minimum gap with intervention |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| 80 mm, 2956795942 | 123.06 s | 131.20 s | 129.60 s | 328 | (12, +8) → (12, −8) | 8.38 → 7.40 s | 50.129 mm |
| 75 mm, 745152550 | 137.52 s | 145.66 s | 144.00 s | 325 | (12, −4) → (6, +8) | 8.52 → 7.78 s | 28.338 mm |

Each CPU replay started at the original seeded fixture. At the intervention, the evaluator verified the captured physical and observation state and recorded the original consecutive slow-control counter. It measured rolling horizontal COM displacement and recorded the first control for which the uninterrupted counter became 408. A slow control is 20 ms. The original fixture and baseline score table hashes matched on every retry. Both successful swimmers completed 144,000 accepted physical substeps with zero fault and visited 49 and 46 cells respectively.

In descending order of sampled times, all 15 actions were eligible for each of three durations (0.8, 2.4 and 8 s). GPU screen results ordered actions within each duration. At 130.4 s (80 mm) and 145.6 s (75 mm), every one-decision action reached 408 before a second decision could change the trajectory. Those same first actions held longer cannot undo the recorded failure. At 144.8 s (75 mm), all 45 combinations were tested over the full horizon and failed. The two successful decisions are the latest recoveries among this tested family. Other multi-command sequences were outside this test.

There were 77 full 180 s native replays, 11,088,000 witness substeps, and no optimizer updates. Execution took 59.28 s for the batch, including repeated baseline replays. The recorded controller and physics are unchanged. Each per-branch result includes its inherited slow controls, first disqualified control (zero for a pass), worst stall, clearance and full-horizon outcome.

[Full native results](attempts.csv) · [Hashes and summary](summary.json)

Reproduce using the existing capture, fork matrices and opt-in `shore_witness` executable with `node tools/pond-shoreline-diagnosis/verify-stall-witnesses.mjs <new-output-directory>`.

# Fresh shoreline forecast validation — December 1

**Retain the current forecast.** Two fresh seed families produced 36 moving starts across three depths, both directions, and approaching, parallel and departing travel. The body-orientation variant introduced more false warnings and missed protective stops that the current forecast caught. The declared criteria for advancing to chooser PPO failed. The app, motor 88, chooser, rewards and physics were kept frozen.

| Depth | Safe passes | False warnings, current → variant | Native stops | Stops caught, current → variant | Previously detected stops missed |
|---|---:|---:|---:|---:|---:|
| 72 mm | 483 | 11 → 12 | 489 | 476 → 467 | 9 |
| 75 mm | 468 | 7 → 9 | 423 | 417 → 411 | 6 |
| 80 mm | 454 | 6 → 6 | 410 | 408 → 407 | 2 |
| Total | 1,405 | 24 → 27 | 1,322 | 1,301 → 1,285 | 17 |

One newly detected stop offset one of the 17 losses in the net count. The variant reduced false warnings in one start, increased them in three, and tied in 32. Among 229 safe passes with sustained useful near-shore movement, warnings rose from 15 to 18. Seven original chooser prefixes reached a protective stop before 8 s. Their early forks were retained, giving 101 reached decisions and 2,727 distinct physical continuations. All scheduled branches at reached decisions produced a usable forecast and either finished or reached the native clearance stop. No resampling, optimization or resets occurred. Execution of the parallel offline fixtures took 52.0 s.

The [individual newly missed stops](newly-missed.csv) all occurred in the counterclockwise fixtures. Fifteen came from maintaining +8°/s on an approach. One was a +4°/s pulse on an approach and one was a straight request from a parallel start. In 15 of the 17, the body forecast reported at most +0.2 mm of clearance. A positive prediction is already a miss under the fixed warning rule. The native stop is a protective envelope event, not proof of physical penetration. Both forecasts use the same predicted COM path. A different envelope orientation can change the raster-nominated minimum as well as the certified gap evaluated at that pose. The current records do not separate those two effects. The follow-up diagnostic is to replay one of the matched misses and identify the first disagreement in projected head and tail clearance against actual geometry at the same instant, including between forecast samples.

The 783 single-command approach continuations all reached the protective stop. This group used persistent commands and one-pulse-then-straight commands from purposefully outward starts. It does not measure success with arbitrary sequences of chooser decisions. See [frozen protocol](protocol.md), [actual starts](starts.csv), [grouped counts](summary.csv) and [decision receipt](decision.json). Reproduce with fresh-build.ps1, fresh-run.mjs and fresh-score.py under tools/pond-flexible-tail-chooser/forecast-ablation using a fresh evidence directory for a new run.

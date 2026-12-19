# Measured tail sweep on held-out swims

The current forecast remains preferred on these starts. The sweep used one 1.05 s root beat recorded in the previously diagnosed 72 mm counterclockwise turn. All 18 new starts used a different seed. They covered both directions at 72, 75 and 80 mm in approach, parallel and departing swims. Thirty-six decision states yielded 972 paired 24 s continuations or native protective stops. Counts describe command branches within the swims, not independent animals.

| Forecast | Caught / 563 stops | Missed stops | Flagged / 109 safe close passes | Flagged / 409 safe finishes |
|---|---:|---:|---:|---:|
| Current | 557 | 6 | 5 | 6 |
| Body orientation | 548 | 15 | 8 | 9 |
| Body orientation with 50 ms native checks and frozen shape | 548 | 15 | 8 | 9 |
| Body orientation with 50 ms native checks and measured beat | 555 | 8 | 14 | 15 |

Relative to the body-orientation forecast, the sweep caught seven additional stops, retained all its catches, and flagged six additional safe close passes. Relative to current, it caught three previously missed stops, lost five catches, and flagged nine additional safe close passes. None of current's close false alarms cleared. A protective stop is a failure to certify the envelope. It does not establish physical bed contact.

The root-level run contains the physical outcomes. During instrumentation we corrected the calibration sampling cadence from one control to the original four-control motor call and used the recorded beat period when no completed period was available at a chooser decision. The initial calibration setup also encountered an already-active inherited request. The qualified pass used the corrected native replay (6,114 accepted substeps, followed by the archived protective stop) and compared against the same held-out outcomes. Only qualified/ contains the final sweep predictions. The scorer rechecked both reference predictions on every branch. The native outcomes took 40.4 s and the final offline rescoring took 17.1 s on this host, excluding build/calibration. No policy training, resets to obtain a success, or installed-pond changes.

The separate Godot replay in tools/pond-flexible-tail-chooser/shoreline-replay uses the **diagnostic** turn, not a held-out result. It shows actual spine geometry, native bed heights, interpolated forecast poses, and the rejected pose at the protective stop. It opens using the included Windows launcher. The original Godot pond still opens normally.

For a clean reproduction, the two stages are sweep-build.ps1 -NativeOutcomes and sweep-run.mjs, followed by sweep-build.ps1 and sweep-qualified.mjs. Stage outputs are create-only. Use a separate checkout or separate evidence path and the original prerequisite builds. The source hashes in the receipts identify what ran; the later build-script switch exposes native-outcome regeneration separately. The per-start confusion counts are in qualified/summary.json.

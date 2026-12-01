# Whole-body path risk

The frozen three-depth chooser at update 128 and motor 88 reproduced all 24 archived shoreline starts. Each replay matched the archived accepted-substep count, pass, native stop reason, minimum certified clearance, maximum stall and mean speed. Evaluation completed six of eight starts at each depth. No optimizer updates ran in this audit.

At each of 4,059 chooser decisions we evaluated both cost rates at exactly the same native state. The parent charged up to 0.10/s for a straight translation predicted to lose whole-body clearance within 12 s. The proposed reward uses the same horizon and maximum cost, estimates curvature from measured horizontal COM travel, and checks a swept body envelope. A reliable current course with insufficient prior travel uses the original straight estimate. Safe close swimming earns zero boundary cost and zero special bonus. The ordinary exploration reward still applies.

| Update-128 decision at 80 mm | Time | Certified gap | Measured COM speed | Old cost/s | New cost/s | Subsequent native result |
|---|---:|---:|---:|---:|---:|---|
| East, phase 8, negative tangent | 2.4 s | 13.655 mm | 10.162 mm/s | 0.03594 | 0 | Completed 180 s |
| North, phase 8, negative tangent | 0.8 s | 20.241 mm | 10.387 mm/s | 0 | 0.05000 | Clearance stop at 4.33375 s |
| North, phase 9, positive tangent | 0.8 s | 19.251 mm | 10.043 mm/s | 0 | 0 | Clearance stop at 3.75875 s |

The two forecast methods warned on 6 and 18, respectively, of 27 decision instants followed by a clearance stop within 12 s. Both warned on 3 and both missed 6. Three former warnings disappeared before stops. Thirty former warnings disappeared on trajectories that continued a full 12 s safely. These are repeated observations from the same swimmers. Subsequent actions and tail motion can change the forecast path, and loss of the conservative clearance certificate does not establish physical contact.

`parent-decisions.csv` contains every matched observation. `parent-classification.csv` summarizes by depth. `parent-replay-receipts.json` identifies the Release executable, arguments, elapsed time and attempted work. Run the existing `depth_eval` with the recorded arguments and `--shore-boundary-audit` to reproduce it in a new output directory. The `shore_boundary_reward_check` target in `tools/pond-flexible-tail-qualification` runs the independent 80 mm controlled-geometry checks in `fixtures.csv`.

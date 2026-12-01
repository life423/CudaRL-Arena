# Frozen shoreline replay and turn-release forecast

Motor 88 drove every trajectory. Chooser +8 completed all 24 fixed shoreline starts. It passed one of the four required 30-minute swims and averaged 41.38% coverage across the four starts. Keep the registered Godot package on appended-16 and motor 88. The package passed all 11 hash checks. Both the geometry change and the forecast remain experimental. This study performed zero optimizer updates.

## Autonomous results

| Frozen chooser | Fixed, 72 / 75 / 80 mm, each of 8 | Unseen, 72 / 75 / 80 mm, each of 12 | Full 30-minute passes | Mean coverage |
|---|---|---|---:|---:|
| Three-depth update 128 | 7 / 7 / 7 | 12 / 11 / 11 | 4/4 | 57.90% |
| Lookahead candidate +8 | 8 / 8 / 8 | 12 / 11 / 11 | 1/4 | 41.38% |

Under the previous certificate the corresponding fixed and unseen totals were 18/24 and 29/36 for update 128, and 18/24 and 27/36 for +8. The same fixture start files matched byte for byte. Both choosers fell short of the requirement for four sustained near-bank swims per depth. Neither had any fixed swimmer reach 15 seconds of near-bank swimming. The candidate's mean near-bank times were 1.74, 1.79 and 1.92 seconds against 10.96 seconds required. Its largest uninterrupted 80 mm shoreline arc was 1.58° against 11.81° required. The two remaining unseen +8 clearance stops were the counterclockwise approaches at 75 mm (65.67 s) and 80 mm (130.94 s). Both update-128 unseen misses were stalls. [All 20 runs, fixture hashes and individual case files](results.json)

| Start | Update 128 cells / longest stall | +8 cells / longest stall | +8 finish |
|---|---:|---:|---|
| Godot start | 185 / 0.00 s | 262 / 3.66 s | 1,800 s, passed |
| Northeast | 195 / 2.58 s | 240 / 12.46 s | 1,800 s, exceeded 8.14 s |
| West | 218 / 0.00 s | 37 / 7.50 s | Clearance stop at 99.566 s |
| Southwest | 201 / 4.76 s | 32 / 1.82 s | Clearance stop at 86.151 s |

The coverage denominator was 345 cells for each start. The two stopped swims retain their coverage to the stop. Each matched update-128 count is also its individual publication floor. The candidate chose positive turn rate 121 times and negative rate three times on the west swim. It chose positive turn rate on all 107 southwest decisions. It never selected zero rate in either swim. The native stall counts, before conversion to seconds, are 183, 623, 375 and 91 for +8. The maximum allowed is 407. No replay reset or replaced a swimmer. The long-swim, individual coverage and near-bank failures ruled out extended trials and publication. [Parent swimmers](replays/parent-80-endurance/cases.csv) · [Candidate swimmers](replays/candidate-80-endurance/cases.csv)

## What the clearance correction established

The substep test first tries the original cheap bound. An inconclusive bound triggers a local comparison against the irregular native bed under each occupied body segment. A footprint check bounds the lowest point on the enclosing ball and bed height over the same horizontal region. If needed, bounded subdivision certifies the union of hemispheres along each capsule. Every accepted patch must clear the original one-micrometre pad. Exhausting the proof budget produces a conservative refusal. The original 11 mm head and 12 mm tail radii, per-substep inspection, native dynamics and timestep apply throughout.

The first comparison used just the local sectors. Independent geometry still found at least 8.83–13.69 mm of capsule clearance at its four later stops. A fixed subdivision of the footprint moved these stops closer to the bank. It still stopped with at least 6.15–7.53 mm of capsule clearance. The final adaptive check moved all four stops to within 0.026 mm of the edge of the protective capsule. These are successively tighter proofs over the same shape. Each stage has its own CPU/CUDA evidence, executable hash and paired frozen replay. [Sector results](../pond-flexible-tail-local-bed-v1/results.json) · [Footprint results](../pond-flexible-tail-local-bed-v2/results.json)

| Final stopped +8 trajectory | Certified minimum capsule gap, mm | Actual modeled body's minimum wet gap, mm |
|---|---:|---:|
| Unseen 75 mm | 0.0149–0.0199 | 4.341–4.422 |
| Unseen 80 mm | 0.0179–0.0229 | 3.831–3.912 |
| West endurance | 0.0112–0.0162 | 3.697–3.778 |
| Southwest endurance | 0.0205–0.0256 | 4.152–4.233 |

An independent surface subdivision produced the capsule intervals to 0.005 mm width. The body's lower bound comes from an enclosing head/tail model and its upper bound from a material point. All four terminal safety stops preceded contact, even allowing for the original pad. The archived native negative gap is a conservative certificate value and cannot measure penetration. The observed data end at the first refused substep. [Capsule certificates](capsule-extrema.csv) · [Physical geometry and terminal state paths](remaining-stops.csv)

The final CPU/CUDA gate passed 442/442 checks across 34 previously refused states. It included head and tail witnesses at the local sloping bed and free surface, 0.5 µm and 1 mm overlaps, a 0.5 µm clear capsule inside the pad, a 2 µm clear capsule outside it, the flat-interior fast path, and 20 ms continuations at the native and half timestep. Maximum CPU/CUDA COM disagreement was 0.00000373 mm and velocity disagreement was 0.00000132 mm/s. Maximum final COM difference at half timestep was 0.000287 mm. Native CPU drove the authoritative policy replays. This parity evidence covers the geometry cohort and short continuations. [Every case](geometry.csv) · [Input hashes](geometry-inputs.json)

## Forecast of a brief turn followed by straightening

We evaluated all 15 actions from each of 30 exact chooser decisions across two withheld seeds and three depths. The sample included clockwise and counterclockwise approach states at controls 160 and 400 and the last archived candidate decision for each seed and depth. Predictions reused the earlier motor calibration with zero refitting on these continuations. From each state we physically compared a held action with the same action for one 0.8 s interval followed by zero rate at the same requested speed for the rest of 24 s. Zero rate retains the accumulated heading target. The 90 straight cases served both arms, giving 810 distinct physical continuations and 900 scored rows. This diagnostic supplied no commands to the autonomous swimmer. [Input states and hashes](release/archived-states.json)

On the 150 pulse trajectories that completed 24 s, predicting the pulse and release reduced mean final horizontal COM position error from 187.37 mm to 16.61 mm. The median fell from 180.84 to 7.40 mm. On those same 150, the archived held-action forecast predicted a stop 69 times, compared with 16 for the new forecast. Of the 300 pulses cut short by the guard, the old forecast predicted positive clearance 89 times and the new forecast did so five times. Those 300 paths have no observed physical minimum for the remainder of 24 s. The classification comparison uses the native guard outcome. Positive predictions can accompany a guard stop that precedes true contact.

Sustained turning also has predictive value. On the 201 completed held trajectories the matching held model had 29.35 mm mean endpoint error. Substituting the release model raised that to 189.04 mm. Keep both action interpretations for a future chooser comparison. The endpoint comparison holds the analytical integration and motor fit constant. The archived-to-new clearance comparison includes both the maneuver semantics and geometry changes. Calibration took 18.01 s and the final autonomous replay batch took 27.02 s on this machine, excluding builds. [All forecast and observed outcomes](release/summary.json)

The five positive predictions on stopped pulse trajectories reported just 0.00030–0.37843 mm of certified room along the predicted paths. Four were requests for zero turn rate. These small bounds describe uncertainty in a future path generated by the motor fit. They offer a poor basis for a hard safety threshold. The conservative query can certify separation without accurately measuring the size of a near-zero gap.

For the next learning comparison, give a copy of the reliable parent both sustained-turn and brief-turn forecasts as observations. Keep the publication gates fixed. The learning evidence should distinguish a clearance refusal from a witnessed collision. All refusals still count as failures for publication.

## Reproduction

Configure the C++ and CUDA builds from `tools/pond-flexible-tail-qualification` and `tools/pond-shore-root-cause` with both `CUDARL_TEST_CAPSULE_FOOTPRINT=ON` and `CUDARL_TEST_CAPSULE_PROOF=ON`. Build `local_shore_eval`, `local_release_check`, `shore_geometry_audit` and `local_bed_check` in Release. The geometry executable takes a fresh CSV path followed by the ordered paths from `geometry-inputs.json`. The paired replay and release drivers take `v3` and require fresh outputs. Their recorded input and executable hashes are in the linked receipts. The original observations, PPO models, reference map, fixtures, and Godot assets remain bound to their original versions.

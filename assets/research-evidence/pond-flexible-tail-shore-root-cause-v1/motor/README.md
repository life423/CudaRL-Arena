# Motor 88 during the north-bank approaches

The 13.97 mm/s measurement is reproducible. It is instantaneous horizontal whole-body COM speed taken immediately before the fourth chooser request on the positive-turn 80 mm approach. It was already 10.30 mm/s before the first choice. At 3.2 s the half-second displacement gave 12.67 mm/s and the displacement over the measured 1.045 s tail beat gave 12.48 mm/s. Stroke phase accounts for part of the instantaneous peak. The swimmer was still traveling 56% faster than the requested 8 mm/s on a whole-beat basis.

## Same-state interventions

Fork the exact two 80 mm north-bank cases under each saved chooser at 0.8 and 3.2 s. On each of the eight captures apply each speed (6, 8, 12 mm/s) with each of three requested rates (−8, 0, +8°/s). Hold these requests for at most four seconds with the original 80 ms motor inference cadence, water forces, physical constraints and native clearance stop. For each branch the capture includes body, targets, beat history, held heading and visitation. Both policies share each initial decision state. On phase 8 they then choose the same speed and rate. On phase 9 the parent chose 12 mm/s at +8°/s while the candidate chose 8 mm/s at +8°/s. At 3.2 s this yielded 15.31 versus 13.97 mm/s instantaneously, with the same 19.2° target. The candidate changed speed choice but still followed the failing turn. These 72 short interventions supplement the separate 15-action and full-duration recovery comparison.

| Rate held from 0.8 to 3.2 s, phase 9 | 6 mm/s requested | 8 mm/s requested | 12 mm/s requested |
|---|---:|---:|---:|
| −8°/s | 10.30 | 10.55 | 11.17 |
| 0°/s | 9.60 | 9.83 | 10.46 |
| +8°/s | 12.36 | **12.48** | 13.58 |

Entries are measured horizontal whole-beat speeds in mm/s. Holding the speed request at 8 and changing the rate from zero to +8 increased actual speed by 2.65 mm/s. Holding the rate at +8 and reducing requested speed from 8 to 6 changed actual speed by just 0.12 mm/s. The other starting phase showed the same sign pattern at 8 mm/s requested, with 9.84, 10.23 and 12.22 mm/s under negative, zero and positive rates respectively.

The learned actuator effect is visible from the first motor evaluation of the *identical* state. At 8 mm/s the negative, zero and positive requests yielded gait amplitude multipliers 0.777, 0.876 and 1.290. Over the next 2.4 s their mean commanded multipliers were 0.854, 0.968 and 1.442. Actual root-yaw swing was 1.147, 1.030 and 1.226 rad with final measured beat periods of 1.215, 1.176 and 1.045 s. The motor physically changed its stroke when receiving the turn request. These interventions isolate the effect of the command on the whole controller. They do not separate hydrodynamic contributions from individual tail parameters. [Paired measurements](matched-speed-turns.csv)

The learned speed objective is a graded Gaussian around the request, supplemented by forward-progress and course scores. It supplies neither a speed cap nor a tracking guarantee. Motor 88 takes the requested speed, body-lateral velocity and course-error-times-speed, but lacks a direct signed longitudinal speed error. In a controlled inference test, set the body and target along +X and vary only measured forward speed to 6, 8 and 14 mm/s. In all eight probe states the 31 input values and three motor outputs were identical across those speeds. This identifies an information gap with aligned course and zero sideslip, without claiming it caused the whole turning overshoot. [Inference controls](aligned-speed-observability.csv) · [Motor inputs](../../../../src/rl/flexible_tail_steering_policy.h) · [Speed reward and stroke decoder](../../../../src/rl/flexible_tail_fast_steering.h)

## Meaning of repeated and zero-rate requests

The chooser writes a *rate* and target speed every 0.8 s. Each accepted 20 ms control rotates the persistent requested heading by rate × 0.02. Repeating +8°/s maintains that rate. Its target advanced 0°, 6.4°, 12.8° and 19.2° on the approach. At 3.2 s the head faced +45.40° and the whole-beat COM traveled at +13.18°, turning at +8.81°/s. These are different physical observables.

| Request at exactly 3.2 s, all at 8 mm/s | Requested heading after 0.64 s | COM course after 0.64 s | COM rate then | Next clearance stop |
|---|---:|---:|---:|---:|
| Reverse to −8°/s | 14.08° | 17.55° | +6.67°/s | No stop through 4 s |
| Straight, 0°/s | **19.20°** | 17.79° | +7.11°/s | +0.70250 s |
| Continue +8°/s | 24.32° | 17.82° | +7.15°/s | +0.68875 s |

The straight request holds the previous target heading precisely while the learned motor continues correcting its existing 6.02° course error and the body carries momentum. Even the reverse request initially continues turning positively. At the same instant, slowing to 6 mm/s and holding heading stayed clear through four seconds. A four-second witness does not establish full recovery; use the study's 40-second forks to evaluate that claim. [Branch outcomes](outcomes.csv)

The motor and interface both matter. A near-bank planner or learned chooser needs the *real* delay of a release and direction-specific speed response. If speed tracking itself is the next correction, the smallest motor candidate change worth testing is one zero-weight-initialized input for measured signed longitudinal speed error, retaining motor 88 and validating actual whole-beat speed for both turn signs. The present audit trained no policy and changed no production behavior.

## Reproduction

The Release native probe consumed 183,562 attempted substeps (183,534 accepted) in 2.09 s. Archived controls include instantaneous and smoothed motion, course and body rates, radius, heading error, physical clearances, and decoded actuator signals. Rows end at the last complete motor chunk; branch outcomes retain the native substep stop clock. [Compressed controls](controls.csv.gz) · [Execution](receipt.json) · [Input identities](bindings.json)

```powershell
cmake --build build/flexible-tail/maneuver-sensor-v1 --config Release --target motor_handoff_audit
& build/flexible-tail/maneuver-sensor-v1/Release/motor_handoff_audit.exe flexible-tail-preview/live_data build/flexible-tail/shore-root-cause-v1 build/flexible-tail/shore-root-cause-v1/motor-replay
```

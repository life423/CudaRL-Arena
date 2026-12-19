# 80 mm counterclockwise shoreline encounter

The one-step actor and motor 88 reproduced the held-out 120 s swim from the saved 2.40 s state. The figure uses archived native COM samples at 80 ms, replayed body forward vectors, native waterline geometry and the native bed contour at 80 mm. COM at every replay decision agreed with the archived trace within 0.001 mm. The actor chose action 14 at the original fork and then supplied every subsequent request.

![Native replay and orientation](shoreline-replay.png)

## What the reference did

It made a moving near-bank pass, then left the band. The native assessment recorded 31 visited cells, 9.06° of clockwise shoreline sweep, 11.44 s of uninterrupted moving near-bank swimming, open-water exit at 92.24 s, and a longest slow interval of 3.68 s. The counterclockwise label describes the fixture start. At 66.4 s COM was still traveling 31.4° toward shallower water; by 72 s it was nearly parallel, 3.6° outward, and by 79.2 s it was moving 22.7° inward. The selected rate was −8°/s from 51.2 to 80 s; the request then passed through −4 and +4 and reached +8 at 81.6 s. The instantaneous decision at 88 s had 13.48 mm certified clearance; the subsequently observed minimum at substep resolution was +0.000799 mm. This is a lower bound on whole-body clearance, not a measured lateral distance from the rim.

Body and COM angles in decisions.csv are signed deviations from the nearest tangent direction: positive toward shallower water, negative toward deeper water. The normal is uphill on the native bed; on the flat interior it is the normal to the surface waterline at the same scaled azimuth. Positive course rate follows the motor's positive-yaw convention. Actual course rate uses the signed difference between two successive half-second COM displacements divided by 0.5 s. These short estimates include tailbeat oscillation. All 15 launch probabilities and the two decoded, clipped forecast inputs are in preferences.csv.

## Gated physical comparisons

Six decision times span the sustained turn, margin loss, tangent pass, steering reversal and subsequent slowdown. All 15 actions at each state were held for one 0.8 s request, then the same greedy policy resumed. All 90 finished with zero protective stops. Mean remaining COM path speed was at least 11.10 mm/s; the longest slow interval was 6.08 s, under the 8.14 s limit. Each stage also had eight separate nearby-state trials with normal displacement −1/0/+1 mm and heading −1/0/+1°, excluding the unchanged case. All 48 finished, with at least 11.25 mm/s mean speed and at most 4.68 s slow. These trials recompute the pose, transform the body and history consistently, keep world-referenced heading requests and visited cells, and let the policy select every action. They are local synthetic perturbations of six points on one trajectory.

At 51.2 s, substituting +8 for −8 at 12 mm/s led to 207.4 mm of useful near-bank travel with zero stall versus 116.6 mm and a 3.68 s stall originally. At 72 s substituting 8 mm/s, +8°/s gave 123.0 mm and a 0.18 s stall versus 113.3 mm and 3.68 s. Near-path tallies count 80 ms segments with both endpoint bounds in (0,20] mm and final rolling COM speed ≥6 mm/s. They are deliberately separate from the original qualification metric. No single one-request fork caused a clearance stop.

## Forecast validation

Native replicas used the selected speed and rate for 24 s (held), or one interval followed by zero rate at the same requested speed for the other 23.2 s (pulse). Greedy was free to change speed and rate. All numbers below are minimum bounds in mm, measured from that decision forward. Negative observed values include the rejected substep and do not establish penetration.

| Start (s) | Held forecast | Held native | Pulse forecast | Pulse native | Greedy native, 24 s |
|---:|---:|---:|---:|---:|---:|
| 51.2 | 9.14 | 0.00515 | −50.91 | stop −6.54 | 0.00515 |
| 66.4 | 3.74 | 0.000379 | 8.72 | 0.000671 | 0.000799 |
| 72.0 | 4.29 | 0.000379 | 0.000074 | 0.000994 | 0.000799 |
| 79.2 | 3.81 | 0.000379 | −10.44 | 0.000082 | 0.000799 |
| 80.8 | −80.00 | 0.000313 | 2.67 | 0.00366 | 0.000799 |
| 88.0 | −80.00 | stop −6.82 | 13.48 | 0.000799 | 0.000799 |

Two forecast warnings out of 12 were false positives for their assumed commands. The other two warnings predicted real native stops under those specific command sequences. Closed-loop inference avoided both. There is a quantitative margin-estimation problem even for positive predictions.

## Reward and credit

The per-fork R19 and A19 columns are 24-decision discounted approach reward and first-action raw GAE (γ=.994, λ=.98, frozen one-step critic, continuing endpoint bootstrap). Forced actions and returns are evaluation measurements only. For the beneficial alternatives at 51.2 and 72 s, 16 additional paired random streams sampled from the frozen chooser after the forced first request. At 51.2 s the alternative's advantage minus the original's averaged −10.98 (paired approximate 95% interval −15.38 to −6.58), and earned reward difference was −1.89 (−2.96 to −0.83). At 72 s the corresponding differences were +0.08 (−0.46 to +0.62) and +0.21 (−0.43 to +0.85). A better greedy continuation is not necessarily a better stochastic continuation. These measurements do not isolate a critic defect, prove a collision, or diagnose a need for a motor or reward change.

The files fork-*.csv contain one-request forks, perturbations and forecast controls (mode 0 = closed loop, 1 = held, 2 = pulse). credit-*.csv contains per-decision reward components and critic estimates for sampled continuations. receipt.json binds the protected inputs. No optimizer, training, or Godot changes.

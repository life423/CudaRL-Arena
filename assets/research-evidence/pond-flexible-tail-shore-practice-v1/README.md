# Shoreline practice with the selected +8 chooser

The experiment stopped after eight additional GPU PPO updates. Two consecutive checkpoints lost open-water finishes. Neither learned to straighten during the scored shoreline decisions. Godot retains its installed appended-16 chooser with motor 88. [Publication decision](data/qualification/decision.json)

| Independent screen | Original +8 | Corrected observations before PPO | Four new updates | Eight new updates |
| --- | ---: | ---: | ---: | ---: |
| Finished moving tangent starts | 18/18 | 18/18 | 18/18 | 18/18 |
| Tangent starts with 15 continuous moving seconds inside 20 mm | 0/18 | 0/18 | 0/18 | 0/18 |
| Longest such interval | 12.00 s | 12.00 s | 12.00 s | 12.00 s |
| Voluntary exits to open water after a near-bank visit | 18/18 | 18/18 | 18/18 | 18/18 |
| Independent approach finishes | 17/18 | 18/18 | 17/18 | 16/18 |
| Two-minute open-water finishes | 6/6 | 6/6 | 4/6 | 2/6 |

The gain of one approach finish was already present with the new observation calculation and identical actor weights. The four failed interior swims at the final checkpoint stopped at the native clearance guard. Their times ranged from 32.49 to 103.69 simulated seconds. One also accumulated 464 stall controls against the 407-control limit. Final fixed-bank, reserved, 30-minute and longer qualification stayed closed. [Case records](data/selection/update-8/open)

## What actually entered training

PPO used one candidate chooser and 1,024 CUDA worlds. The two training processes took 448.2 seconds in total from launch to exit. Half the worlds practiced uninterrupted interior exploration, a quarter practiced moving approaches and a quarter practiced swimming tangent to the bank. PPO selected the action in all three groups. Only the tangent group could earn the additional reward of up to 0.16 per simulated second for safe along-bank transport. Leaving the band ended that bonus. Existing exploration credit still applied.

| Depth | All PPO decisions | Tangent first decisions inside band / all tangent starts | Tangent decisions inside band | Decisions earning tangent reward |
| --- | ---: | ---: | ---: | ---: |
| 72 mm | 21,760 (33.2%) | 363/363 | 2,527 | 1,778 |
| 75 mm | 21,888 (33.4%) | 363/363 | 2,503 | 1,757 |
| 80 mm | 21,888 (33.4%) | 342/342 | 2,473 | 1,748 |

The 768 audited placements were balanced by direction at every depth, with 7.01–15.97 mm clearance, 10.91–11.28 mm/s actual speed, and at most 9.56° deviation from the local tangent. All 1,068 actual tangent starts had their first PPO decision inside the band, including respawns. There were 65,536 total training decisions and zero decisions at other depths. [Placement audit](data/preflight/tangents.csv) · [Training counts](results.json)

## What the chooser did with the forecasts

Shoreline placement, local observations, the tangent reward and the sustained-swimming test use the same whole-body clearance function. The fixed evaluation starts preserve their historical coordinates. The physical substep safety guard remains independently active. Forecasts project a moving pose over 24 seconds. A terrain map nominates the most constrained forecast pose, and the reported clearance uses the shared geometry there and at the starting pose. This is an estimate of future motion.

On 450 archived state/action pairs with two physical continuations each, the forecasts distinguished 92/93 cases where holding the turn alone was safe and 30/42 where straightening after one decision alone was safe. All 480 first-layer weights for each forecast vector changed. Zeroing both vectors moved an average 2.88% of the final policy's probability mass but changed zero of 30 highest-probability actions. Straight requests received only 0.29% mean probability on those states, down from 0.47% for the original +8. Separate ablations and swaps are recorded. [Forecasts, weights and interventions](results.json)

On matched independent tangent replays, the original repeated its preceding turn direction at all 182 near-bank decisions with a preceding action. The final candidate did so at all 181. The trace-enabled evaluator reproduced all scored case rows. The chooser earned the movement reward while sustaining a turn and leaving the bank. This demonstrates that genuine near-bank exposure and rewarding tangent movement alone did not teach a timely release.

## Matched steering releases

At the 2.4-second decision in each of six independent parallel swims, the final candidate requested another sharp turn. Initial whole-body clearance ranged from 9.42 to 14.58 mm and actual horizontal speed from 11.16 to 12.51 mm/s. We forked the full native state at each decision, including the motor, policy inputs, course history and visitation memory. The two intervention arms held the same requested speed and requested zero course rate for one or three decisions, then returned control to the candidate. These interventions ran exclusively in the offline scorer. [Protocol and input hashes](release-diagnostic/protocol.json)

| First decision after the fork | Futures completing 16 seconds | Mean discounted reward earned | Mean time in fully near-bank decision intervals |
| --- | ---: | ---: | ---: |
| Chooser retains control | 6/6 | 3.549 | 5.20 s |
| Straighten for 0.8 s | 6/6 | 3.417 | 6.00 s |
| Straighten for 2.4 s | 6/6 | 3.886 | 6.67 s |

Near-bank time in this table sums complete 0.8-second intervals in the band. The separate 15-second sustained gate requires continuous motion. All 18 futures stayed physically accepted for the 16 seconds. At least one release duration increased the measured return in every matched state. The 2.4-second release beat the chooser in four of six, and lost in the other two. The chooser immediately reinstated the original turn in all 12 interventions. On average it assigned just 0.181% probability to straightening at any speed. All 120 unaltered decision endpoints and actions matched the archived trajectories within 0.0001 mm in COM position. [Case results and frozen critic values](release-diagnostic/results.json)

The frozen critic also supplies an imperfect short-term learning signal here. We reconstructed the first eight temporal-difference residuals with the training discount 0.994 and GAE parameter 0.98, using the same critic before and after each action. Of the eight interventions with a higher measured 16-second return than their control arm, five had a **lower** reconstructed eight-decision advantage than their matched control. The branches were deterministic interventions. This comparison measures how the existing critic scores those traces and does not estimate a stochastic policy's expected lifetime return.

For the next learning comparison, start the training sampler on new moving states where both continuing and releasing are plausible. Measure actual stochastic release samples and their short-horizon advantages against realized returns before extending the run. Retain the open-water selection gate. These six matched fixtures remain evaluation-only. [Checkpoint selection protocol](selection-protocol.md)

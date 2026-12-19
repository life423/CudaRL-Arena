# Learning when to end a turn

The candidate stopped after one CUDA PPO update. It missed the open-water and moving-approach retention floors. The installed Godot chooser and motor 88 matched their original hashes after the run. [Selection decision](data/selection.json) · [Protected files](data/bindings.json)

The 1,024 worlds supplied 24,576 decisions at a fixed 0.8-second cadence, with 24 decisions per rollout. The depth counts were 8,160 at 72 mm and 8,208 each at 75 and 80 mm. The trainer completed 96 actor and 96 critic optimizer steps in a process that took 201.67 seconds. Training included 269 protective clearance stops. These occurred in the separate training worlds. [Native counters](data/update-1.json) · [External timing](data/update-1.receipt.json)

| Independent development test | Starting chooser | After PPO |
| --- | ---: | ---: |
| Two-minute interior swims passing safety and stall checks | 6/6 | 5/6 |
| Moving approaches passing safety and stall checks | 17/18 | 15/18 |
| Safe finishes from near-parallel starts | 12/12 | 12/12 |
| Near-parallel starts with 15 seconds of uninterrupted movement in the 20 mm band | 0/12 | 0/12 |
| Longest uninterrupted moving interval in that band | 12.0 s | 12.0 s |

The 75 mm counterclockwise approach stopped on clearance at 17.00 seconds. The 72 mm clockwise parallel and inward cases stalled for 12.12 and 10.50 seconds. The 80 mm moving interior case stalled for 8.28 seconds. Each stall exceeded the 8.14-second individual limit. This ended the experiment before long-duration qualification. [Per-case outcomes](data/selection.json)

## What PPO experienced

Halving the candidate's output logits before training increased the mean initial straight-request probability on the six reserved states from 0.32% to 4.07%. All 36 deterministic development results at initialization reproduced the parent. After PPO the mean initial probability on the reserved states was 3.48%. Each policy's most likely decisions safely finished all six 16-second replays. Across those 120 decisions per policy, neither the parent nor the candidate requested straight swimming. [Held-out replays and summary](data/results.json)

During training, there were 2,596 decisions where the creature was already turning, its measured clearance was positive and at most 20 mm, and at least one maneuver forecast showed positive clearance. This filter measures predicted room. Physical outcomes can differ from the forecast. [Recorded training decisions](data/training/request-decisions-1.csv)

| Sampled request | Decisions | Mean recorded GAE advantage |
| --- | ---: | ---: |
| Continue turning in the same direction | 2,157 | +0.95 |
| Straighten | 170 | +0.06 |
| Reverse the turn direction | 269 | −0.20 |

On these same observations, PPO reduced the mean probability of straightening from 6.31% to 5.58%. The advantage means pool different physical states and cannot identify the best maneuver at any particular instant. An informative next check is to compare the value estimates with realized returns for those actions from identical, recoverable training-only states and keep the six reserved states independent. [Protocol](protocol.md) · [Measurements](data/results.json)

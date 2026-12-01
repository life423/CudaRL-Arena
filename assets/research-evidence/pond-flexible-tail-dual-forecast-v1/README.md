# Dual-forecast chooser from update 128

The selected checkpoint, **+8**, finished all 24 fixed shoreline starts and 34 of 36 reserved starts. Its longest uninterrupted visit to the scored near-bank band was **1.04 seconds**. Each depth requires four swimmers to reach 15 seconds. The experiment closed at this gate. Godot continues to use appended-16 with motor 88. [Publication decision](data/qualification/decision.json)

| Native test | Update 128 | Selected +8 |
|---|---:|---:|
| Fixed bank cases at 72 / 75 / 80 mm, out of eight each | 7 / 7 / 7 | 8 / 8 / 8 |
| Reserved approaches at 72 / 75 / 80 mm, out of twelve each | 12 / 11 / 11 | 12 / 11 / 11 |
| Fixed swimmers with 15 s near the bank, out of eight per depth | 0 / 0 / 0 | 0 / 0 / 0 |
| Independent 15-minute open-water finishes | 5/6 | 5/6 |
| Standard four 30-minute swims | 4/4 in the archived parent replay | Skipped after rejection |

The two reserved misses for +8 were counterclockwise approaches from seed 745152550 at 75 and 80 mm. Native clearance stopped them at 62.879 and 68.684 simulated seconds. Update 128 completed both. Its own two misses elsewhere were stalls. Mean near-bank times for +8 were 1.74, 1.78 and 1.88 seconds by depth. The maximum 80 mm arc was 1.61° against 11.81° required. The 57.9% coverage threshold, four individual coverage floors, 8.14-second stall limit, longer endurance and native/Godot playback remain due for any future finalist that clears the shoreline stage. [Parent replay](../pond-flexible-tail-local-bed-v3/results.json) · [Candidate traces](fixed-traces.zip)

## What the chooser learned

Across the fixed swims, 5,352 successive decisions contained 317 reversals and 5,035 continued turns. There were zero transitions to straight. At all 54 subsequent decisions taken inside the near-bank band, the chooser kept its previous turn direction. In a separate offline test on 30 archived difficult states, it changed four of the parent's 15-way choices while retaining the previous turn direction in every state. Zeroing both forecast vectors in the trained network changed zero of those 30 greedy actions. The logits could still change while preserving the selected action. [Offline decisions](candidate-policy.csv) · [Measured outcomes and action counts](results.json)

The fixed starts were placed at approximately 15 mm by the older conservative bound. The native clearance measurement used to score near-bank time read **21.03–38.39 mm** at those same initial poses. All 24 started outside the scored 20 mm band. The tangent-training placement also uses the older bound. The next focused check is to measure actual training exposure inside the scored band. If exposure is sparse, place separate parallel practice starts using the qualification clearance measurement. Keep the existing fixed cases, motor, collision certificate and open-water checks. Provide both signs and safe exits, letting PPO choose each maneuver.

## Training and selection

A fresh full-session copy supplied the actor, critic and optimizer history. The separate chooser received its original 35 inputs followed by 15 predicted 24-second clearances for holding each action and 15 for applying it for 0.8 seconds and then straightening. Straightening retains the accumulated heading target. New input weights and their optimizer moments started at zero. The forecasts use measured motor response, incoming course, curvature and a sampled terrain envelope. They are policy observations. The physical substep guard always uses native geometry. GPU actor logits and critic predictions were exactly equal at initialization on 1,024 worlds. All 24 baseline screen case records also matched with the expanded actor. [Equivalence evidence](data/preflight)

| Additional PPO updates | Interior finishes / 6 at 2 min | Bank finishes / 18 at 2 min | Longer selection |
|---:|---:|---:|---|
| 0 | 5 | 17 | Reference, 5/6 interior and 16/18 bank |
| 8 | 6 | 17 | Selected, 5/6 interior and 17/18 bank |
| 16 | 6 | 18 | Rejected, 2/6 interior and 18/18 bank |
| 24 | 3 | 17 | Rejected on the short screen |
| 32 | 5 | 18 | Outside the top two on the short screen |

The independent longer selection used 900 seconds in the interior and 180 seconds on bank starts. Its seed, ranking, budget and publication rules were fixed before training. The +8 actor hash was frozen before the first reserved case. Four CUDA blocks took 393.45 seconds of externally measured training-process time, including 388.78 seconds in GPU rollout physics, 0.27 seconds in GPU inference and 0.41 seconds in GPU PPO kernels. These timers exclude compilation and external CPU assessments. The 262,144 on-policy decisions included 87,040 at 72 mm (33.20%), 87,552 at 75 mm (33.40%) and 87,552 at 80 mm (33.40%). All three depths included respawns. The training ledger recorded 169 clearance stops and zero posture stops. [Training protocol](selection-protocol.md) · [Checkpoints, learning curves and per-swimmer scores](data)

## What the forecasts and clearance checks established

On 30 saved states and 15 actions per state, 93 matched actions completed only when held and 42 completed only when followed by release. The two forecasts correctly distinguished both outcomes for 92/93 and 30/42 respectively. The motion model still mispredicted some trajectories, particularly exits. Physical clearance decisions never depend on these estimates. [Forecasts](forecast.csv) · [Physical comparison](../pond-flexible-tail-local-bed-v3/release/summary.json)

All four protective-envelope stops from the preceding study reproduced at the head. In every stopped pose the normal certificate reached its 8,192-patch work limit. The same geometric test with a larger **offline-only** allowance certified separation in 9,013–13,501 visits. Independent surface measurements placed the protective capsule 0.011–0.026 mm clear, with 3.70–4.42 mm of clearance for the modeled body. This establishes separation at the refused substep. Later motion was never observed. Training and publication tests used the existing work limit, pad, body dimensions and physical equations. [Proof termination records](proof.csv) · [Independent capsule bounds](../pond-flexible-tail-local-bed-v3/capsule-extrema.csv)

# Chooser credit and exploration pilot

Start three independent first updates from the copied 35-input three-depth session 128, with its critic and Adam state. Expand the two forecast vectors with zero input weights. Use the same corrected 65-input observer, physical rewards, fitted gait, frozen motor 88, training starts, phase distribution and seeds in every arm. Never consume an evaluation start as PPO experience.

Collect one stochastic on-policy batch of 24 consecutive decisions in each of 1,024 CUDA worlds. Each world samples from the same actor before any optimization. Episodes follow the existing native terminal and time-limit rules. Reserve 512 lanes for interior swimming, 256 for moving approaches and 256 for tangent practice, across all three depths. Preserve the existing safe-transport, visitation, stall, clearance and physical along-bank reward. Apply all 15 actions according to their learned probabilities.

| Arm | GAE segment | Entropy coefficient |
| --- | ---: | ---: |
| Short reference | 8 decisions | 0.01 |
| Long | 24 decisions | 0.01 |
| Entropy pulse | 8 decisions | 0.03 |

Each arm starts with byte-identical weights, optimizer, world states and experience. For the eight-decision arms, bootstrap continuing internal segment edges from the frozen next value. All arms use four passes through the same shuffled 24,576 rows with 1,024-row minibatches. Thus the short reference has the historical credit window but the same optimizer cadence as its matched alternatives. Preserve gamma 0.994, lambda 0.98, clip 0.2, the 0.015 minibatch KL cutoff, and the 0.05 whole-batch limit. One collection, one PPO update per arm, 360 seconds of trainer wall allowance, 385 seconds external timeout. Save all candidates independently. One batch isolates initial learning responses and cannot establish sustained training effects.

Screen automatic navigation first. For selection, exclude the six original parallel fixtures and their six exact-state forks. Use the remaining 12 tangent starts, 18 independent approaches and six two-minute interior swims. Require 6/6 safe interior finishes, no fewer approach finishes than the better of the two untreated baselines, and safe 15-second tangent swims at each depth with both directions represented. Rank eligible checkpoints by sustained cases, safe approaches, then total interior coverage. Freeze the choice before reading the six reserved states. Score all arms afterward on common random draws from those six states, without intervening in any action. A probability change alone cannot qualify an arm. No further updates or hyperparameter tuning in this pilot.

If selected, apply the full existing publication procedure including 24/24 fixed bank, at least 34/36 unseen, sustained near-bank swimming, per-swimmer stall and coverage floors, 4/4 30-minute swims, at least 57.9% mean coverage, extended endurance and native/Godot parity. A failed gate closes this comparison. The installed project retains its existing model until qualification completes.

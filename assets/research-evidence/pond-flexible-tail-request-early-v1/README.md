# First two minibatches of the shoreline chooser update

The first optimizer step retained the starting pass counts. The second introduced a clearance stop, which ended the run before step three. Neither checkpoint reached 15 seconds of continuous near-bank movement. The installed Godot chooser and motor 88 passed their original hash checks. [Selection and timing](data/selection.json) · [Checkpoint hashes](data/checkpoint-hashes.json)

| Chooser | Interior | Moving approaches | Safe near-parallel finishes | Near-parallel swims reaching 15 s |
| --- | ---: | ---: | ---: | ---: |
| Frozen pre-update copy | 6/6 | 17/18 | 12/12 | 0/12 |
| After 1 minibatch | 6/6 | 17/18 | 12/12 | 0/12 |
| After 2 minibatches | 6/6 | 16/18 | 12/12 | 0/12 |
| Previously archived full update, 96 minibatches | 5/6 | 15/18 | 12/12 | 0/12 |

All three fresh screens used the same 36 starts across 72, 75 and 80 mm. The longest continuous moving interval in the 20 mm band was 12.0 seconds for each chooser. The sole difference in the 36 step-one case summaries was a rise from 40 to 42 visited cells on one 80 mm inward approach. At step two, the 75 mm counterclockwise approach hit the native clearance stop at 17.87375 seconds. The same start completed 120 seconds before training and at step one. All three choosers also had an 8.20-second stall in the 80 mm clockwise parallel approach, above the 8.14-second limit. [Step-one cases](data/screen/step-1/approach/80/cases.csv) · [Step-two cases](data/screen/step-2/approach/75/cases.csv)

Native CUDA PPO collected 24,576 decisions across 1,024 worlds, verified every sampled action, old probability, reward and raw advantage against the prior reconstruction, and completed two paired actor and critic steps. Collection, verification, saving and the first optimizer step together took 194.73 seconds. All three independent swimming screens took 7.44 seconds in total. End-to-end execution took 204.71 seconds, excluding compilation. The trainer awaited the screening result after each step. [Protocol](protocol.md) · [Optimizer ledger](data/training/optimizer.csv)

On the same 2,596 recorded near-bank turns with positive forecast room, mean straightening probability was 6.3135% before training, 6.3152% after step one and 6.3096% after step two. The archived full update yielded 5.5774%. These are offline forward passes on matched observations. Initial and archived endpoint probabilities reproduced the CUDA records within 0.00000007 absolute. The frequencies describe the chooser across these states and do not identify which action caused the new stop. [Matched policy measurements](data/matched-policy.json)

No checkpoint qualified for the final fixed-bank, unseen-start, 30-minute, coverage, extended endurance and Godot playback tests. The installed policy remains active.

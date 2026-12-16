# Whole-rollout PPO on the flexible-tail chooser

The new chooser failed the development screen at its second optimizer step. Godot still loads appended-16 and motor 88. The first step retained all previously safe development swims, including the 75 mm counterclockwise approach that the earlier 1,024-example optimizer step lost. It reached no additional sustained shoreline finishes. [Protocol](protocol.md) · [Selection, timing and checkpoint hashes](data/result.json)

The native CUDA collector used 1,024 worlds for 24 newly collected 0.8 s requests each. Final world and visit state, starting actor and collection metrics matched the archived temperature-0.5 arm byte for byte. Each new actor and critic step used the same 24,576 decisions once, averaged over 24 GPU batches. The existing time-ordered GAE calculation still spans up to 19.2 s. The 23,119 adjacent decision pairs excluded resets. Of 21,877 pairs after a turning request, 16,810 continued the same sign, 3,919 reversed and 1,148 straightened. These describe experience collected before the first step. [Pair counts](data/training/pairs.csv) · [GPU timing and substeps](data/training/rollout.csv)

| Chooser | Greedy bank | Sampled bank, T=0.5 | Interior greedy / sampled | Tangent finishes | Sustained ≥15 s |
|---|---:|---:|---:|---:|---:|
| Parent | 17/18 | 35/36 | 6/6 and 12/12 | 12/12 | 0/12 |
| Step 1 | 17/18 | 35/36 | 6/6 and 12/12 | 12/12 | 0/12 |
| Step 2 | 16/18 | 36/36 | 6/6 and 12/12 | 12/12 | 0/12 |

The best deterministic tangent interval stayed at 12.0 s. The clockwise 80 mm parallel case still stalled for 410 controls against the 407-control limit. Across the six independent 16 s diagnostic forks, each greedy policy finished six swims and continued the prior direction 52 times, reversed three times and straightened zero times when room was forecast. All 96 sampled continuations per actor at the original diagnostic temperature of 1.0 finished. None sustained 15 s in the band. [Step 1](data/held-out/step-1.json) · [Step 2](data/held-out/step-2.json)

## Held-out 75 mm case

The parent and first step took the same first 24 requests on the successful approach. The second step selected 6 mm/s at +8°/s over 8 mm/s at +8°/s by 0.00482 percentage points and stopped at 16.935 s. A post-screen diagnostic changed the first choice at 0.8 s to 8 mm/s for 0.8 s. At 1.6 s the same step-two chooser resumed greedy control and reached 120 s, 33 cells and zero stall. Its minimum signed clearance bound was only +0.00000102 mm. This outcome is limited to that replay. No diagnostic request entered learning. [Choices](data/held-out/first-decision.json) · [Intervention](data/held-out/speed-only-step-2/assessment/cases.csv)

A read-only reconstruction at the same saved observation decomposed each step using the preceding Adam first moment and the saved post-step second moment. The step-two score margin (8 minus 6) was −0.00037227. Omitting only carried first-moment history in that arithmetic gave +0.00003955. History alone gave −0.00038008. Reconstructing the full step matched all stored parameters within 1e−9. This isolates a ranking effect on one observation. The alternative weights were never saved or run. [Reconstruction](data/held-out/momentum.json)

The trainer and checkpoint screens ran for 200.65 s, including 124.50 s in GPU physics and 53.47 s in GPU observation, inference and bootstrap. Compilation and additional offline diagnostics are separate. The failed gate closed this single rollout after two of four permitted passes. No final 24/36 bank qualification, long swims or promotion ran. The 11 protected Godot files matched the deployment manifest after the study.

# Separate speed and turn learning, December 15, 2026

**Closed. Preserve split step 2 for research. Godot remains on appended-16 and motor 88.** Steps 2 and 3 finished all 84 short development swims safely. None demonstrated the required sustained movement along the bank. Step 4 regressed in open water. No checkpoint advanced to final qualification.

[Protocol](protocol.md) · [Matched comparisons](comparison.json) · [Control results](joint/result.json) · [Split results](split/result.json) · [Step 2 actor](split/training/actor-2.bin) · [Step 2 optimizer](split/training/optimizer-2.bin)

| Chooser and optimizer step | Fixed bank /18 | Sampled bank /36 | Fixed interior /6 | Sampled interior /12 | Tangent finishes /12 | Sustained /12 |
|---|---:|---:|---:|---:|---:|---:|
| Joint 0 | 17 | 35 | 6 | 12 | 12 | 0 |
| Split 0 | 17 | 36 | 6 | 11 | 12 | 0 |
| Joint 1 | 16 | 34 | 6 | 12 | 12 | 0 |
| Split 1 | 17 | 36 | 6 | 12 | 12 | 0 |
| Split 2 | 18 | 36 | 6 | 12 | 12 | 0 |
| Split 3 | 18 | 36 | 6 | 12 | 12 | 0 |
| Split 4 | 18 | 36 | 6 | 11 | 12 | 0 |

## What changed

One chooser uses the same frozen 65-input, 32-feature representation and inherited scores in each arm. The control learns 15 pair corrections. The split learns three speed corrections and five turn corrections. Each pair score is the sum of the corresponding speed and turn scores. PPO uses one joint probability ratio and the original physical requests, reward, critic initialization, seeds, temperature, timing and episode handling. Both new actor readouts started at zero with fresh Adam moments. The inherited chooser and motor stayed frozen.

The [offline comparison](projections.json) tested three initializations on 24,576 training observations. Using the maximum logit in each row and column preserved every greedy choice. The initial sampling distribution still changed. Split step 0 gained a sampled bank finish and lost an interior swim to a 10.62 s stall. The first trained split step restored that interior finish. Each arm collected its own on-policy data. Only steps 0 and 1 have matched control checkpoints. One rollout per arm cannot separate the effect of factorization from the different experience it produced.

## What the swimmer did

- On the [75 mm counterclockwise approach](split/screen/step-2/approach/75/traces/approach_ccw.csv), the parent requested 8 mm/s at +8°/s at 0.8 s. [Joint 1](joint/screen/step-1/approach/75/traces/approach_ccw.csv) requested 6 at the same turn rate and stopped at 16.935 s. Split 2 retained the 8 request. It first differed from the parent at 6.4 s, asking for 8 instead of 12 at +8°/s. It finished 120 s with positive certified clearance. That lower bound was very close to zero. These traces establish observed outcomes, without isolating a single action as the cause.
- On the [80 mm clockwise parallel start](split/screen/step-2/approach/80/traces/parallel_cw.csv), split 2 first changed the turn from −4 to +8°/s at 7.2 s while keeping 12 mm/s. The longest stall fell from 410 to 238 controls (8.20 to 4.76 s). The limit is 407.
- In the 40 s tangent tests at [72](split/screen/step-2/tangent/72/cases.csv), [75](split/screen/step-2/tangent/75/cases.csv) and [80 mm](split/screen/step-2/tangent/80/cases.csv), split 2 recorded zero stalled controls and a sustained exit in every case. The most total time in the 20 mm band was 12.64 s. The best uninterrupted movement at ≥6 mm/s was 12.00 s clockwise and 7.76 s counterclockwise. Both directions at each depth need 15 s. Even perfect speed during the observed visits would have been insufficient.
- [Split 4](split/sampled/step-4/1958547746/75/cases.csv) stopped at 38.74 s on the sampled 75 mm moving interior start. Training ended there. Step 2 is the earliest clean short screen and is preserved for analysis. The 24 fixed bank, 36 unseen, four half-hour coverage, endurance and playback gates remain untested.

## Timing and checks

Each native CUDA arm ran 1,024 worlds for 24 decisions with a 0.8 s interval and a 19.2 s credit window. [Joint collection](joint/collection.json) took 39.40 s and [split collection](split/collection.json) took 39.82 s. Including initialization, evidence, checks and optimization, the arms took 55.23 s and 71.24 s respectively. Their evaluation portions were 12.79 s and 30.71 s. The full pair collected 49,152 decisions and used 126.47 s excluding builds. Longer evaluation time in the split arm reflects the additional checkpoints.

The [trainer](../../../tools/pond-flexible-tail-chooser/request-split.cu) audited sampled probabilities against CPU inference. The joint rollout matched the archived final world state and counters byte for byte. The [runner](../../../tools/pond-flexible-tail-qualification/split-chooser-study.mjs) checked all eleven deployed files, identical held-out fixtures and the training inputs at each stage. The [bindings](split/bindings.json) identify source, binaries and assets. The prior-source archives preserve the three shared files as hashed in the earlier approach-credit study.

Recheck the saved comparison without training with `node --test tools/pond-flexible-tail-qualification/split-chooser.test.mjs`. The native `split_policy_test` target covers action mapping, probabilities and gradients. These checkpoints use a separate research format.

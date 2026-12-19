# Approach reward pilot, December 15

**Closed at the second optimizer step.** The separate actor changed but the test outcomes did not improve. Keep appended-16 and motor 88 in Godot. [Protocol](protocol.md) · [Results](data/result.json) · [Training inputs](data/bindings.json)

The [earlier CPU replay](../pond-flexible-tail-collector-profile-v1/shadow.json) matched all 18 archived traces across 216 branches. Of 576 decisions across the two moving starts, 178 qualified for extra credit, all on lane 306. The three sustained swims came from that same lane and random stream. Adding this credit to discounted earned returns changed the highest-scoring first request in 0 of 8 matched comparisons.

One 1,024-world native CUDA collection produced 24,576 fresh decisions. The complete cycle took 60.41 s including 17.82 s of development evaluations. The comparison with the original rollout matched inputs, actions, probabilities, values, physical outcomes and final payload exactly before optimization. Mean reward rose from 0.172088 to 0.173089. Only 261 decisions earned extra credit, or 1.06% of the rollout.

| Depth | Total decisions | Moving approach | Starting in band, moving | Newly credited |
|---|---:|---:|---:|---:|
| 72 mm | 8,160 | 2,016 | 191 | 94 |
| 75 mm | 8,208 | 2,064 | 166 | 59 |
| 80 mm | 8,208 | 2,064 | 207 | 108 |

[Exposure](data/training/exposure.csv) uses depth indices 0, 1 and 2 for 80, 75 and 72 mm. No interior decisions received the bonus.

| Step | Fixed bank | Sampled bank | Interior fixed / sampled | Tangent finishes | Sustained at least 15 s |
|---|---:|---:|---:|---:|---:|
| Starting chooser | 17/18 | 35/36 | 6/6 and 12/12 | 12/12 | 0/12 |
| 1 | 17/18 | 35/36 | 6/6 and 12/12 | 12/12 | 0/12 |
| 2 | 16/18 | 36/36 | 6/6 and 12/12 | 12/12 | 0/12 |

Both post-step actor hashes differ from the earlier whole-rollout study. All 36 development case CSVs across the three screens matched their counterparts byte for byte. The best moving near-bank interval remained 12.0 s. The inherited 80 mm clockwise case stalled for 410 controls against a 407-control limit. The new 75 mm counterclockwise stop at 16.935 s triggered the retention gate. All 21 requests on that failed swim matched the original step-two failure. [Decision comparison](data/held-out/decision-comparison.json)

No final bank, unseen, long-swim or live adoption test ran. One paired seed and two optimizer steps cannot establish whether this reward change would ever help. Keep the original reward for the next isolated action-interface comparison. Run the saved checks with `node --test tools/pond-flexible-tail-qualification/*.test.mjs`. The pilot command was `node tools/pond-flexible-tail-qualification/sequence-ppo-study.mjs --approach-credit` and it refuses to overwrite its results.

# Shoreline PPO credit and exploration comparison

The 19.2-second credit window produced the strongest first update on independent navigation screens. It restored two approach finishes and one interior finish relative to the 6.4-second reference. All three candidates missed the sustained near-bank gate. No candidate entered final qualification or Godot. [Selection decision](data/selection.json)

## What changed in learning

All three arms learned from exactly the same stochastic CUDA batch collected by a copy of chooser 128. The copy added 30 zero-weight forecast inputs and used the previous study's corrected local clearance observations. The import reproduced the entire parent checkpoint byte for byte, including Adam state. Supplying identical inherited observation values produced identical GPU logits and critic outputs after input expansion. We evaluated both the original observer and the corrected observer at zero updates to measure any behavioral difference. Motor 88 and the installed files matched their protected hashes. [Expansion check](data/input-expansion.json) · [Input bindings](data/bindings.json)

| Policy | Two-minute interior finishes | Moving approach finishes | 15-second near-bank swims | Straight probability at six reserved decisions |
| --- | ---: | ---: | ---: | ---: |
| Original update 128 | 5/6 | 17/18 | 0/12 | 0.318% |
| Corrected observer, before learning | 5/6 | 15/18 | 0/12 | 0.384% |
| 6.4-second credit window | 5/6 | 15/18 | 0/12 | 0.306% |
| 19.2-second credit window | **6/6** | **17/18** | 0/12 | 0.323% |
| 6.4 seconds, higher entropy | 5/6 | 14/18 | 0/12 | 0.333% |

Every policy finished all 12 independent 40-second tangent starts. The longest continuous interval swimming inside the band was 12 seconds for each policy. Selection was frozen before evaluating the six original fork states. From those states each candidate finished all 96 stochastic 16-second swims and all six greedy swims. The higher-entropy arm sampled 118 straight decisions across 1,920 held-out decisions, compared with 98 for the short reference and 113 for the long arm. No greedy arm straightened at any of its 120 decisions. None of the stochastic trajectories sustained 15 seconds in the band. The 96 trajectories per policy repeat six initial states with matched random draws. [Development screens](data/screen) · [Reserved-state results](data/summary.json)

## Exploration and credit assignment

Each chooser decision spans 0.8 simulated seconds. The historical rollout has eight decisions. Gamma is 0.994, leaving 88.66% of a reward's weight after 16 seconds. Removing discounting changed zero of the 12 archived intervention rankings over that interval. Lambda is 0.98. Raising it to 1 in the eight-decision calculation left all five missed beneficial interventions. Extending the calculation to 16 or 20 decisions at the original lambda reduced the misses from five to three. The reference is the reward physically earned over 16 seconds. The critic estimates future reward beyond that window, so a disagreement does not alone establish a prediction error. [Archived return decomposition](data/summary.json)

In the new on-policy batch, 1,807 decisions were followed by a true physical terminal within 20 decisions and before collection ended. Their full realized discounted returns need no endpoint prediction. The inherited critic overestimated these failure-conditioned returns by 4.05 reward units on average. Mean absolute error of the **training targets** against those same returns fell from 2.96 with eight-decision GAE to 0.54 with 24-decision GAE. This measures target quality on overlapping pre-failure samples. It does not establish that the trained critic generalizes to all pond states. Time limits kept their native endpoint bootstrap. CPU and GPU advantage calculations agreed to within 0.000016 across all rows. [On-policy transitions](data/on-policy.csv) · [Advantage checks](data/arms.csv)

The batch contained 6,144 approach, 6,144 tangent and 12,288 interior decisions. There were 8,160 decisions at 72 mm and 8,208 each at 75 and 80 mm. Inside the tangent lesson's 20 mm band, the parent sampled 89 straight requests out of 3,351 decisions. Its mean straight probability there was 2.36%. The earlier 0.18% measure came from a different checkpoint and six specific states.

Of 2,732 in-band opportunities with a preceding turn and three observable decision slots, the policy independently began 74 straight sequences. Twelve reached a second consecutive straight choice and **zero reached a third**. This count uses collection ticks 1 through 21 inclusive, requires a live preceding decision and stops counting at episode boundaries. Only the entry decision must be inside the band. The earlier matched forks showed that a three-decision release sometimes earned more physical reward. Here PPO had no such complete sampled example from these entries. Reward depends on actual motion and exploration; it assigns no bonus for choosing straight.

The entropy coefficient was 0.01 for the two window arms and 0.03 for one update in the entropy arm. All used actor Adam 0.0003, critic Adam 0.001, gradient norm cap 1, probability-ratio clip 0.2, minibatch KL cutoff 0.015 and whole-batch KL limit 0.05. Whole-batch KL was 0.00605, 0.00599 and 0.01000 for short, long and higher entropy. Clip fractions were 4.94%, 3.76% and 7.77% respectively. The higher-entropy arm moved the most and lost an approach finish. This experiment cannot isolate the effect of learning rate or clipping because neither varied. [Optimizer measurements](data/arms.csv)

## Budget and next experiment

One shared collection across 1,024 GPU worlds supplied 24,576 unique transitions. Each of three independently restored candidate copies took one PPO update, four passes and 96 actor/critic Adam steps. The short arms used three bootstrapped eight-decision segments within that common batch. Grouping and optimizer cadence were identical across arms. The native process took 187.2 seconds from launch to exit, including 182.8 seconds through collection and evidence preparation. Each optimizer took 0.04–0.06 seconds. The common collector's own result has zero optimizer steps; each candidate's steps and checkpoint are recorded separately. [Execution receipt](data/execution.json) · [Protocol](protocol.md)

Keep the longer credit window for the next comparison. Test a PPO policy that can **learn the duration of any speed-and-turn request**, including continued turning and straight travel. Compare it against fixed-duration decisions, retain fast opportunities to reconsider, and score the same independent open-water and shoreline tests. This targets the measured absence of sustained release experience while keeping the choice, timing and steering direction with the learned policy.

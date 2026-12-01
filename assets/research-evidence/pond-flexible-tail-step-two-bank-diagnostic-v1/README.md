# Which request caused the 75 mm shoreline stop?

At 0.800 s the one-step chooser requested 8 mm/s and the two-step chooser requested 6 mm/s. Both requested +8°/s. Both saw the identical COM position (424.403, −75.000, −170.401) mm, a rolling speed of 10.130 mm/s, instantaneous speed of 10.300 mm/s and a 62.999 mm whole-body clearance bound. That single 0.8-second speed request determined the outcome under either chooser's normal most-likely continuation.

| Chooser after the intervention | Baseline | Swap only speed | Swap only turn rate | Swap both |
| --- | ---: | ---: | ---: | ---: |
| One-step | Finished 120 s | Stopped 17.86875 s | Finished 120 s | Stopped 17.86875 s |
| Two-step | Stopped 17.87375 s | Finished 120 s | Stopped 17.87375 s | Finished 120 s |

All turn-only trace files matched their baselines byte for byte. Both-component swaps matched the corresponding speed-only files. Each baseline reproduced its archived case table, starts and placed physical states. The saved native world immediately before the fork included the body, motor, actuator state, visit memory, current course request and clock. Independently restoring either snapshot yielded the same observations, sampled outcomes and deterministic scoring files, byte for byte. [Bindings and held-out reservation](held-out-receipt.json)

## Physical response

| First request at +8°/s | Mean COM speed over request | Mean signed COM course rate | Body heading / travel course at end | End X / Z |
| --- | ---: | ---: | ---: | ---: |
| 8 mm/s | 10.11 mm/s | +16.69°/s | 49.05° / 69.83° | 427.90 / −177.61 mm |
| 6 mm/s | 10.06 mm/s | +16.16°/s | 50.24° / 69.41° | 427.92 / −177.56 mm |

The motor's requested heading had reached 64.92° in both cases. Angles use +X as zero and positive rotation toward −Z. COM speed uses horizontal path length. The rate uses the change in whole-body travel direction from the half-second rolling COM displacement. This small early difference accumulated. At the common time 17.84 s, the two native baseline paths were about 3.3 mm apart. The shoreline bound was 0.0785 mm on the one-step path and 0.00328 mm on the two-step path. The 8 mm/s branches visited 35 cells and finished back in open water at (203.72, −168.23) mm, with an endpoint bound of 63.0 mm. The 6 mm/s branches stopped near (304, −376) mm after five cells. No stall was recorded.

Even the passing path reached a minimum certified substep bound of just +0.0000252 mm. The failed branches registered −10.545 and −10.526 mm at the protective check on the attempted substep. These are conservative signed bounds. They do not measure physical penetration into the bank. [Native guard](../../../src/rl/flexible_tail_transition.h#L104) · [Deterministic physical and reward traces](credit/continuations--1.csv)

## What PPO could learn from the outcome

These are **discounted rewards earned** from the decision through the next 19.2 seconds or the physical stop. The raw GAE is a reconstruction at this reserved state using each chooser's contemporaneous critic, γ = 0.994, λ = 0.98 and a continuing-state bootstrap at the window edge. The critic predicts the value of a state. Each held-out GAE comes from the consequences of the branch and was never used for an optimizer step.

| 0.8-second request, followed by most likely choices | Transport | Visited water | Clearance stop | Total earned | Raw GAE, step 1 / step 2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 8 mm/s | +0.320 | +4.470 | 0 | +4.790 | +12.990 / +12.972 |
| 6 mm/s | +0.279 | +3.944 | −4.406 | −0.183 | −3.220 / −3.233 |

Stall, regional discovery and tangent-only reward were zero in both branches. The first request itself earned +0.61072 either way. Over the entire held-out swim, cumulative undiscounted reward after the fork was +36.165 for finishing and −0.501 for stopping. The collection critic yielded first-action raw advantages of +13.040 and −3.151 under the same deterministic continuations. The corresponding advantages normalized with the saved batch statistics were +3.244 and −0.758. [Component calculations and individual results](results.json) · [Reward implementation](../../../tools/pond-flexible-tail-chooser/train.cu#L540)

**Sampling the way PPO collects data gave a different answer.** We forced only the first request and then drew freely from the frozen policy, using 32 common random streams per chooser and speed. With the one-step chooser, 30/32 stopped for either speed. With the two-step chooser, 29/32 stopped at 6 and 30/32 at 8. All counts refer to the 19.2-second window. The mean paired difference in earned return (8 minus 6) was −0.060 for step one and −0.196 for step two. Approximate paired 95% intervals were [−0.155, +0.036] and [−0.570, +0.179]. The raw GAE means at 8 versus 6 were −7.031 versus −7.031 for step one and −7.003 versus −6.766 for step two. The continuation that made the 8 mm/s cue valuable in deterministic playback was rarely sustained during stochastic collection. The panel does not establish that 6 mm/s is the better stochastic choice.

## Why one optimizer step mattered

At the fork the logit margin favoring 8 over 6 changed from +0.000490 to −0.000218. Reading the two saved Adam checkpoints reconstructs a −0.000468 contribution from carried first-moment history and −0.000240 from the second minibatch's incoming gradient, using the actual updated second moment for both terms. Their sum agrees with the observed margin change within 0.000001. On all 24,576 saved observations the mean step-one-to-two KL was 0.00000148. Reconstructed CPU inference changed the most likely choice on 131 rows (0.53%). This was a small distribution shift with a large consequence at a near tie. [Optimizer reconstruction](optimizer-effect.json)

Of 2,064 moving-approach decisions at 75 mm in the training rollout, 87 entered the second minibatch. None of the 32 closest 75 mm moving observations by unweighted 65-feature RMS distance entered it. Across those 32 there were nine samples of 8 mm/s at +8°/s and one of 6 mm/s at +8°/s. The actual mean raw advantages on their respective sampled trajectories were −6.081 and −1.747. Those observations and subsequent actions differ, so the comparison measures local training exposure only. [Neighbor rows and minibatch membership](results.json)

**Next experiment.** Compare the current collection temperature (1.0) against 0.5 from separate copies of step one. Previous softening halved the logits. A temperature of 0.5 restores their former scale at initialization while retaining stochastic action selection. Use the same temperature in sampling, stored likelihoods, old/new PPO ratios, entropy and KL. Keep the rewards, motor, actions and curriculum fixed. Pair independent moving starts and seeds. Measure safe sampled continuations, earned return, action diversity, open-water retention and sustained near-bank swimming before accepting additional minibatches. Keep this exact fixture and its branches outside training. No optimizer steps, checkpoint promotion or Godot changes were performed during this diagnostic.

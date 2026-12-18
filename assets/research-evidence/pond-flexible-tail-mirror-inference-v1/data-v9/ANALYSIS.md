# Installed chooser and motor inference analysis

Capture: deterministic argmax using chooser `appended-coverage-v3/update-16`
and frozen motor `rate-response-v1/update-88`. The top-level manifest records
24 episodes, 12 mirrored fixture pairs, 120-second horizons, 1,191,462 attempted
substeps, zero resets and `optimizer_updates: 0`. Full decision vectors, all
chooser logits/probabilities, reflected-observation counterfactual logits and
probabilities, motor response intervals, episode summaries and input hashes
are retained alongside this report.

## Measured facts

- The installed 15-action chooser's rate mapping is `action % 5` to
  `[-8,-4,0,+4,+8]` degrees/second, repeated at 6, 8 and 12 mm/s. The
  `+4` actions are indices 3, 8 and 13. Source accepts all indices in range;
  these indices were not selected or exercised in this capture. The mapping
  is also used by Godot's argmax path.
- Across 1,842 decisions from the new 72/75/80 mm bank and approach episodes,
  the chooser selected `-4` 920 times, `0` 417 times, `+8` 385 times, `-8`
  120 times and `+4` zero times. This establishes broad avoidance of `+4` in
  these tested states, not in every possible state.
- At each corresponding speed, the `+4` logit was below its `-4` counterpart
  in most sampled states: 1,502/1,842 (81.5%) at 6 mm/s, 1,360/1,842 (73.8%)
  at 8 mm/s and 1,542/1,842 (83.7%) at 12 mm/s. The summed softmax probability
  for `+4` averaged 0.133 versus 0.256 for `-4`; `+4` probability exceeded
  `-4` in 321/1,842 states. This describes the captured state distribution;
  it does not establish an intrinsic directional policy bias.
- The corrected mirrored setup reflects the complete initialized creature and
  request. The real pond observations are not exact reflections: initial
  reflected observations differ by up to 0.0532, with the largest mismatch in
  local bank-normal-up input. The outline includes asymmetric angular
  harmonics, so this is an environment-layout confound. Do not use raw
  north/south episode differences to claim an intrinsic policy bias.
- A separate counterfactual applies the exact reflection transform to each
  recorded observation, then queries the frozen actor without advancing
  physics. Comparing **turn rate only** (allowing speed choice to differ), the
  reflected turn request matched the opposite of the original at all 24 first
  decisions (control 40), but at 258/1,842 decisions overall after the
  trajectories diverged. This shows initial turn equivariance in these cases;
  the later aggregate is confounded by the evolving state distribution and is
  not a clean causal estimate.
- Twelve of 24 physical episodes reached 120 seconds. Twelve stopped on the
  native clearance guard, each within about 3.89–4.34 seconds. In each depth,
  mirrored pairs had the same pass/fault outcome, but paired fault times
  swapped with orientation. These 120-second results are diagnostics, not a
  whole-pond qualification.
- Existing motor-88 rate-probe data report achieved `+4` rates of +3.367 and
  +4.034 degrees/second and `-4` rates of −3.801 and −3.756 in two phase cases.
  The mean absolute responses are 3.701 versus 3.779 degrees/second (about
  2.1% difference), with opposite direction of the small phase-specific
  deviations. The probes pass the study's `±4` tests, but they are only two
  phase cases and are not the new matched mirrored-state motor test.
- The old southwest 30-minute trace's 370 requests were **+8**, not +4. Its
  `+4` count was zero; the old trace had 1,451 `−4`, 384 straight, 44 `−8`,
  and 370 `+8` decisions. Across the four saved 30-minute traces, `+4` was
  never selected. This corrects the earlier misreading.

## What was not established

- No motor request was forced. Therefore the new capture does not directly
  compare achieved `+4` versus `−4` response under matched physical states.
- The new mirror trajectories do not isolate the chooser from the asymmetric
  pond geometry. The counterfactual isolates the policy query but does not
  integrate either transformed observation through physics.
- These diagnostics do not establish that changing the chooser's `+4`
  probability will improve safe bank handling, indefinite swimming, coverage,
  or depth transitions.
- No PPO, training, optimizer, model update, checkpoint overwrite, physics
  change or Godot adoption occurred.

## Recommendation

Treat the `+4` deficit as a measured action imbalance on these trajectories;
orbit direction and other state-distribution effects are possible explanations.
The strongest immediate reason to defer PPO is that increasing a selected
action count is only a proxy: past chooser candidates improved some bank
metrics while losing sustained useful bank movement or long-swim retention.
The current project plan already calls for comparing useful movement along
the bank with safe exits before another sustained chooser PPO run
(`docs/AI_STATUS.md`, current “Next” item). Do that analysis on preserved
training traces, then write a fresh finite PPO protocol if it identifies an
objective/curriculum change that addresses the demonstrated failure.

The user's new standing authorization permits planning and future training;
it does not reopen the closed budgets or authorize replacing the installed
chooser. Any training should fork a preserved candidate, keep motor 88 frozen,
use new output/checkpoint paths, retain the incumbent and held-out tests, and
stop on the preregistered retention or physical gates.

# Split motor audit: why left turns lose the tail beat

Independent read-only audit, 16 December 2026, of the `.worktrees/minimal-foundation` worktree (including uncommitted files). Method: source reading plus CPU decoding of archived actor weights and CSV analysis in a scratch folder outside the worktree. No training, no simulation, no checkpoint writes, no Godot.

Web version: https://claude.ai/artifact/7Eb5aaQoJtqsW2JGLs5vE6

## Update after decoder-stall-map-v2 (headroom decoder rejected)

My proposed decoder, (1 − |b|)·tanh(A·L) + b, was implemented exactly. It failed, and the fault is in my proposal.

1. **Wrong premise.** I said it would stop trim from feeding the stroke's feedback. It doesn't: L is still computed from the measured root angle, and the bias shifts that angle.
2. **Built-in cost.** The (1 − |b|) factor cuts stroke amplitude by up to 25% exactly when the motor steers hardest.
3. **Primary-set collapses barely moved.** In the primary trim-matches-turn set, collapses went 67 → 71. Most of the rise from 118 to 142 came from opposed-trim stress trials: 51 → 71, 16 of them projected +29 at 0.25.
4. **Zero-trim equality was guaranteed by construction,** since b = 0 gives the old formula exactly. It does not count as evidence.

**Inference:** the new decoder gives at least as much mean tail deflection per b, yet turns less. So much of the old decoder's turning likely came from tanh compressing the stroke on the trim side, i.e. an implicit stroke asymmetry, rather than from mean deflection.

## Update after Experiment 1 (decoder-stall-map-v1)

I checked these results independently against `cases.csv` and `decisions.csv`:

- **Exact symmetry.** The physics mirror twins match exactly. With projection, the trajectories of every motor are mirror-exact: mean-root mismatch ≤ 0.002 rad, except +29 at 0.25, where the near-rest term entered.
- **Native asymmetry.** Without projection, mirror pairs differ by 0.09–0.46 rad, so the asymmetry is in the networks.
- **Split-32 under held trim.** At held trim −0.20 on left turns, the root parks at −0.545 rad with a standard deviation of only 0.015 rad. Under sustained trim it really is a near-stationary state, so the original "stationary solution" description applies here. In the closed-loop evaluation the same failure shows up as a 0.1 rad quiver.
- **+29 at the same trim.** +29 keeps oscillating: root standard deviation 0.31 rad, amplitude factor 1.26, frequency factor 0.83. Split-32's amplitude factor at that trim is 1.24, so the difference is not the amplitude level.
- **Cost of projection.** Projection cuts zero-trim swing by 15–19% for every motor.

## Corrections after Codex's review (16 December, 22:00 UTC)

1. **The "stall" is not a frozen root, and there are two failure modes.** Root beat statistics from `beats.csv`, mean per start:

   | Case | Root cycles | Mean swing | Cycles over 0.6 rad |
   |---|---|---|---|
   | Split-32 left 30–90° | 26–27 | 0.10 rad | about 1 |
   | Split-32 right 60–90° | 24 | 0.53–0.55 rad | about 1 |
   | +29 right 60–90° | — | 0.45–0.52 rad | 3–5 |

   - **Left turns collapse the beat** into a fast, small (0.1 rad) oscillation on one side.
   - **Right large turns keep a one-sided but moderate beat.**
   - The "stationary solution" wording in Diagnosis 1 is withdrawn. "Amplitude collapse under trim" is the measured fact.
2. **Trim magnitude alone does not explain the collapse.** Over the first 2 s of left 30°:

   | Motor | Mean trim | Turn-side share | Outcome |
   |---|---|---|---|
   | +29 | −0.170 | 0.65 | Kept full beats (swing 1.03 rad) |
   | Split-32 | −0.189 | 0.80 | Collapsed |

   The collapse depends on how each propulsion head responds under trim. That is what Experiment 1 isolates.
3. **Motor 88 never receives input 17.** Use the "speed error forced to zero" figures for 88: amplitude 0.91 with the root on the + side vs 1.17 on the − side, mirror difference 0.62. The conclusion stands.
4. **The frozen skip still feeds propulsion through permitted inputs.** The amplitude row has −0.024 on 5, +0.019 on 6, −0.065 on 15 and −0.014 on 16. The frequency row is similar. Answer 6's "no longer affects propulsion" is wrong. The effect is small and inherited.

Labels: **[established]** = shown in code or measured from archived data. **[hypothesis]** = proposed mechanism with a named test. Please challenge both.

## Headline

Left turns fail because the tail stops beating, not because propulsion is too weak. Every motor so far uses a reflex decoder: the tail target is computed from the root's own measured phase, so a strong enough trim holds the root on one side and the rhythm stops. Because the split can no longer steer with amplitude, it needs much larger trims. Its "direction-free" propulsion path is also lopsided, because its phase inputs carry direction. Together these move the stall threshold to 30° on the left and 60° on the right.

**Recommendation:** don't keep the split as is, and don't return to +29 as the base (+29 turns partly by spending amplitude, which is the same mechanism as its surge). Instead:

- Build one shared network whose outputs are exactly mirror-odd (trim) or mirror-even (amplitude, frequency) by construction.
- Use a decoder whose rhythm trim cannot stop.
- Start with two zero-training replays that test whether these are the real causes.

## Key numbers

| Figure | Meaning |
|---|---|
| 0.93 | Share of decisions with the root on the turn side, left 30°, **split update 0** (the stall existed before any PPO update) |
| 0.61 | The same left 30° turns under +29, which keeps beating |
| 1.25 vs 0.79 | Split-32 amplitude factor with the root on the negative vs positive side. Motor 88 already shows 1.16 vs 0.88 |
| ≈0.003 | Typical KL per update against a 0.015 target. Actor weights moved 5.8% (L2) over 32 updates |

## Diagnosis

### 1. The rhythm is a reflex, and reflexes can stall [established in code, measured]

**How the decoder works.**

- Tail target = `tanh(A · L(phase) + trim)`, in `src/rl/flexible_tail_fast_steering.h:352-375`.
- The phase is the root's own measured yaw and yaw rate, normalised by their radius (`:354-359`). It is not an internal clock.
- The fitted gait readout is 0.772 on phase position, 1.068 on phase velocity and 1.061 on the near-rest indicator. These are decoded from `flexible-tail-preview/live_data/fitted-gait.bin`, flat indices 2109–2111.

**Why it can stall.** The beat continues only while the velocity term keeps pushing the root through centre. If trim holds the root on one side and its rate stays near zero, the phase sits at about (±1, 0) and the target holds the root there. That is a stationary solution of the closed loop.

**What the eval-32 traces show** (`build/flexible-tail/motor-split-v1/study/eval-32/controls.csv`):

- Left 30°: the root was on the turn side in 94% of decisions, with mean phase position −0.89, and speed fell to 5.6 mm/s.
- Right 60° and 90°: the same pinning (98%), and those turns failed too.
- Right 30°: the root was on the turn side only 75% of the time, and the beat survived.

### 2. The split made the motor need much larger trims [measured]

Means over every decision of the four starts. Candidate policy, from `eval-13` (+29) and `eval-0` / `eval-32` (split) `controls.csv`. Trim = applied yaw offset in radians, limit ±0.25. Amplitude = exp(ln2·tanh a).

| Turn | +29 trim | +29 turn-side | +29 amplitude | Split-0 trim | Split-0 turn-side | Split-32 trim | Split-32 turn-side |
|---|---|---|---|---|---|---|---|
| Left 15° | −0.010 | 0.60 | 0.97 | −0.037 | 0.75 | −0.049 | 0.74 |
| Right 15° | +0.051 | 0.49 | 0.90 | +0.190 | 0.60 | +0.136 | 0.54 |
| Left 30° | −0.045 | 0.61 | 1.03 | −0.164 | 0.93 | −0.167 | 0.94 |
| Right 30° | +0.085 | 0.54 | 0.92 | +0.208 | 0.75 | +0.187 | 0.75 |
| Left 90° | −0.187 | 0.68 | 1.40 | −0.191 | 0.95 | −0.182 | 0.95 |
| Right 90° | +0.231 | 0.94 | 1.39 | +0.238 | 0.97 | +0.236 | 0.98 |

**+29:** at 15° and 30° it steers with trims of 0.01–0.09 rad and keeps beating. On large turns it raises amplitude to about 1.4 and reaches 14–18 mm/s on left 60–90°. That is the steering-by-amplitude pump behind the surge.

**The split:** it removed that path by design, so from update 0 it steers 30° turns with trims of 0.16–0.21. **Removing direction from propulsion took away the motor's only turning mechanism that doesn't stall.**

### 3. The "direction-free" propulsion path is lopsided [measured]

The propulsion path reads inputs 5, 6, 13, 15, 16 and 17 (`src/rl/flexible_tail_steering_policy.h:89-92`):

| Input | Meaning | Source |
|---|---|---|
| 5 | Root yaw / phase radius | `:412-417` |
| 6 | Normalised root yaw rate / phase radius | `:412-417` |
| 13 | Requested speed / 8 mm/s − 1 | `:446` |
| 15 | Passive yaw / 0.2 rad | `:448` |
| 16 | Passive yaw rate / 0.8π | `:449` |
| 17 | (Fresh whole-beat speed − requested) / 8 mm/s | `:452-453` |

Inputs 5, 6, 15 and 16 change sign under mirroring.

**Decode check:** the split actor-32 decode reproduced the logged amplitude and frequency logits to 3.7×10⁻⁷ over 6,784 decisions. The passive state must come from the control *before* each decision to match.

| Actor (propulsion inputs only) | A, root on + side | A, root on − side | mean \|A(x) − A(mirror x)\| |
|---|---|---|---|
| Motor 88 | 0.88 | 1.16 | 0.59 |
| +29 = split 0 | 0.88 | 1.15 | 0.63 |
| Split 16 | 0.85 | 1.19 | 0.62 |
| Split 32 | 0.79 | 1.25 | 0.60 |

Notes on this table:

- Root side means phase position above +0.3 or below −0.3. Mirror = negate every odd input.
- The 88 and +29 rows set every other input to zero (aligned course).
- The bias is inherited from 88 and was amplified by split training.
- Averaged over a beat it adds only about −0.02 to the latent, so it is **not** a big steady trim. Its effect is a side-dependent loop gain.
- **[hypothesis]** That gain is why the stall threshold differs by direction.

Correction to an earlier interim note: the beat-averaged figure rules out "lopsided amplitude plus left trim adds into a large steady bias".

### 4. The physics is mirror-symmetric by construction [established in code; no simulation run]

I read `src/physics/flexible_tail.h:59-248` and found these symmetric under z → −z:

- Yaw joints rotate about y. Pitch rotates about z and is held at zero in planar tasks.
- The head is an ellipsoid with symmetric half-width, and the tail stations are symmetric in z.
- Drag is per local axis on |relative velocity| (even). The Stokes and rotational terms are isotropic.
- Bending stiffness and damping, the 3 Hz servo (ζ = 0.9) and the torque clamp are symmetric.
- Gravity and buoyancy act along y.

Symmetry breaks outside the physics:

- The fitted gait's near-rest term (+1.061 on an even input) gives a one-sided kick at rest.
- The steering head's even part: (trim(x) + trim(Mx))/2 averages −0.08 to −0.14 logit with the course inputs zeroed.
- **The evaluation's left/right pairs share an unmirrored starting tail phase,** so every left/right comparison mixes direction with starting phase.

### 5. PPO barely moved the policy [measured]

From `build/flexible-tail/motor-split-v1/study/training/updates.csv`:

| Quantity | Value |
|---|---|
| KL per update | 0.0019–0.0034, against `target_kl` 0.015 (`tools/pond-flexible-tail-steering/train.cu:46`) |
| Clip fraction | 0.5–1.7% |
| Entropy | Constant 0.6568 = 3 × (½ ln 2πe − 1.2). log-std is the fixed constant −1.2 (`train.cu:47`), so the 0.01 entropy bonus has no gradient |
| Explained variance | 0.97–0.98 |
| Reward mean | 0.107 → 0.111, with a three-update sawtooth from the request schedule |
| Actor weights | Moved 5.8% L2 between update 0 and update 32 |

Most of what defines split 32 was already present at split 0.

## Five most important findings, ranked

1. **The action decoder can stall the rhythm.** Trim and rhythm share one reflex loop driven by the root's own phase, so a large trim pins the tail. This explains:
   - the failed left 30° turns
   - every failed 60° and 90° turn
   - the lost "principal beat"

   Evidence: turn-side share of 0.93–0.98 on every failed split case. *(Pinning measured; mechanism strongly supported but not isolated.)*
2. **The split removed the turning mechanism that doesn't stall.** It forces trims of 0.16–0.21 rad at 30° where +29 used 0.05–0.09. *(Measured; present at update 0.)*
3. **Masking does not make propulsion direction-free.** Amplitude differs by about 0.6 between a state and its mirror. *(Measured; its causal share of the left/right gap is a hypothesis.)*
4. **The gates can't see these defects.**
   - Left/right pairs aren't mirrored.
   - Speed accuracy isn't inside the turn or straight gates.
   - Turns are tested only at 8 mm/s.

   Examples: right 15° passes at 12.1 mm/s on an 8 mm/s request; from rest the motor runs 12.08 mm/s at 8 requested; changing-request legs "complete" with 81.6° mean course error.
5. **Training settings can't move far from the inherited policy in 32 updates.** σ is fixed, KL is 5× below target, and the trim skip is frozen. That skip carries −2.10 on input 4, −2.21 on 8, +1.47 on 7, −1.75 on 10 and −1.71 on 11.

## Recommended architecture

**Policy: one shared, mirror-equivariant actor.**

- One trunk (for example 31→64→64 tanh), fully trainable, with no frozen skip. Distil it from parity-projected +29 on ordinary states.
- Exact equivariance: let M negate the odd inputs. Then:
  - trim = (g₀(x) − g₀(Mx))/2
  - amplitude = (g₁(x) + g₁(Mx))/2
  - frequency = (g₂(x) + g₂(Mx))/2

  This changes only the deterministic mean, so the Gaussian log-probability, ratio and clip are unchanged. One σ per output covers both mirror images. It costs one extra forward pass.
- Optional odd **stroke-asymmetry** output: more amplitude on one half-beat. This is how fish turn while still beating, and it restores steering-by-amplitude as an explicit, bounded, symmetric control.
- Learned per-output log-std, initialised near −1.2.

**Decoder: a rhythm that trim cannot stop.**

- **Preferred:** an internal phase oscillator. It advances at 2π·f₀·frequency, with weak entrainment to the measured root phase. Target = tanh(bias + A·W(φ) + asym·|W(φ)|), where W is the fitted waveform evaluated on the internal phase. PPO still chooses every quantity each 80 ms, and no force or velocity is imposed. Andrew should decide whether this counts as a decoder or as scripted propulsion.
- **Cheaper alternative:** target = (1 − |b|)·tanh(A·L) + b, with |b| bounded relative to A. This reduces stalls but does not remove the stationary solution.

**Observations:**

- sin and cos of course error and of facing error
- speed error and speed ratio
- requested rate
- yaw rate
- lateral velocity
- internal phase as sin and cos
- passive yaw state
- **the previous action of every head** (the coordination channel the split removed)

## Next three experiments, in order

1. **Decoder stall map with mirror-twin starts (zero training, CPU replay).**
   - **Setup:**
     - Build exact mirror twins of the fixed-suite starts by negating root and passive yaw angles and rates, lateral velocities and z.
     - First step both twins with mirrored targets and confirm the physics stays mirrored to float precision.
     - For split 32, +29 and 88, hold the trim output at 0, ±0.05, …, ±0.25 while the amplitude and frequency heads run normally.
     - Repeat with the propulsion heads parity-projected.
   - **Measure:** turn-side share, complete beats and speed over 6 s.
   - **Confirms** decoder stall plus lopsided gain if pinning appears above a trim threshold that differs by side and becomes symmetric once projected.
   - **Refutes** the decoder hypothesis if there is no stall at fixed trim, or projection changes nothing.
2. **Parity-projected replay of existing actors (inference only).**
   - **Setup:**
     - Run split 32 and +29 with trim = odd part and amplitude/frequency = even part.
     - Use the fixed-turn suite on mirror-twin starts, the 36-case rate grid, the incident fork, and straight swims including from rest.
     - Score left/right agreement and speed error alongside the current gates.
   - **Confirms** that symmetry by construction is safe if left and right agree within about 15% and straight swimming holds. If projected +29 keeps its 30° turns without the surge, it becomes the distillation source.
   - **Refutes** it if large regressions appear. Then distil a fresh equivariant actor rather than reusing these weights.
3. **Matched training comparison (needs Andrew's authorization).**
   - **Setup:**
     - Arm A: equivariant shared actor with today's decoder.
     - Arm B: the same actor with the clocked decoder and stroke asymmetry.
     - Same budget, 3 seeds each, learned σ, a step size that reaches KL of about 0.01, and a mirror-paired diverse sampler.
     - Gate on mirrored suites with speed error inside every skill.
   - **Confirms** the decoder was the ceiling if B beats A on 60°/90° and on combined speed-and-turn tracking with no stalls.
   - **Refutes** it if A ≈ B. Then the next lever is the bounded heading command and the reward.

## Preserve, modify, retire

| Decision | Component | Reason |
|---|---|---|
| Preserve | `physics/flexible_tail.h`, clearance and posture guards, beat-course feedback, PPO core with duration-aware GAE, fork/replay/CPU-CUDA parity tooling, all protected checkpoints (88, +29, split 32, fitted gait) | Symmetric, verified, reproducible |
| Preserve as diagnostic | Split motor (FTYO5) and its masks | It cleanly showed what happens when amplitude cannot steer |
| Modify | `decode_program` (`fast_steering.h:341-377`) | Rhythm that can't stall, trim with headroom, optional stroke asymmetry. Version it |
| Modify | `observe_phase` / `observe_program` (`steering_policy.h:394-454`) | Declare a parity per input, sin/cos angles, previous action. Add a unit test that a mirrored world gives M × observation |
| Modify | `train.cu:46-48` | Learned log-std per output, larger or KL-targeted actor step, seeds as a parameter |
| Modify | Evaluation suites | Mirror-twin starts, speed error inside every skill, turns at 6/8/12 mm/s, a turn-side-share / beat-continuity metric |
| Retire from active training | Frozen linear skip; signed product inputs 8–12 feeding amplitude | The skip holds the inherited trim coupling out of PPO's reach; the products made amplitude direction-dependent |

## Answers to the twelve questions

1. **Why does the left turn lose the beat?** On left 30° turns the root sits on the turn side 94% of the time with trim −0.17: the stall. Right 30° stays at 75%, and right turns stall too at 60°. The asymmetric pinning and the lopsided gain are measured. That the gain sets the side-specific threshold is a hypothesis. The unmirrored starts also contribute.
2. **Is the physics symmetric?** Yes, by code reading. The asymmetry lives in the networks, in the fitted gait's near-rest term, and in the unmirrored evaluation starts.
3. **Did the split remove coordination information?** Yes. It removed the only turning mechanism that doesn't stall. Propulsion can't see turn need, and steering can't see the amplitude it is about to get, even though steering authority through tanh depends on amplitude.
4. **Would a shared rhythm signal help?** No. Both paths already read 5, 6, 15 and 16, so a rhythm feature built from shared inputs is redundant. The missing exchange is turn need → propulsion (which the split exists to block) and previous action → steering (safe).
5. **Is the decoder effective?** Fine for straight swimming. For turning, no: trim and rhythm share a reflex loop with a stationary state. Phase scaling only rescales the measured rate.
6. **Is the frozen skip harmful?** Yes, for trim. Its large signed coefficients saturate the 0.25·tanh trim by about 30°. In the split it no longer affects propulsion. Retire it via distillation.
7. **Do the rewards conflict?** Yes, through the decoder. On a turn, trim stalls the beat, and the Huber speed cost (`train.cu:399-408`) plus the speed-weighted alignment and rate credit (`fast_steering.h:474-505`) then punish the slowdown. PPO is pushed toward smaller trims and under-turning. Transport also pays up to 12 mm/s whatever the request.
8. **Can symmetry techniques help?** Yes. The two-pass equivariant projection is exact, compatible with PPO and cheap. Mirrored-data augmentation only encourages symmetry. Tied-weight layers work but need more code.
9. **Are 32 updates enough?** Enough to show the starting defect (split 0 already stalls). Not enough to judge what the architecture could learn, given KL ≈ 0.003, fixed σ and a 5.8% weight change. γ 0.995 per 80 ms (about a 16 s horizon) and λ 0.97 are fine. The critic is accurate.
10. **Do the gates measure real swimming?** Not fully:
    - Right 15° passes at +51% overspeed.
    - From rest, 12.08 mm/s passes at 8 requested.
    - Changing-request legs "complete" with 65–82° course error.
    - Left/right pairs are unmirrored.
    - Turns are tested only at 8 mm/s.
11. **Is there a deeper representation problem?** Yes:
    - The rhythm generator is the measured root, so steering can switch off propulsion.
    - Symmetry is handled by masks and hand-built signed products instead of by construction.
    - The unbounded heading integrator (from the earlier review) decides how often these states occur.
12. **Retain, modify, revert, or change architecture?** Something else, built from both. Keep the split's lesson that amplitude must not see direction, but enforce it with parity. Restore coordination with a shared trunk and previous actions. Bring back amplitude steering as an explicit odd stroke asymmetry. Change the decoder. Distil from projected +29 only if experiment 2 shows it keeps its turns.

## Possibly overlooked

- Turn-side share as a standing metric: cheap, and it flags a stalled beat before speed or course does.
- Mirror-twin evaluation and an observation/action symmetry unit test.
- Stroke asymmetry as the steering control.
- The previous action as an input.
- An open-loop envelope map on the clocked decoder, so you know which rates are reachable at which speeds before asking PPO for them.
- The one-sided near-rest gait kick.

## What would change this recommendation

- **No stall at constant trim on mirror twins** → the decoder isn't the ceiling. Focus on the steering head and the command interface instead.
- **Projected +29 keeps 30° turns both ways without the surge** → start from it and defer the decoder change.
- **The physics twin check diverges beyond float precision** → there is an implementation asymmetry I missed by reading, and it takes priority.
- **A longer, higher-KL, three-seed run of the split keeps the left 30° beat** → the problem was budget, not representation.

## Limits

- Trim-head mirror figures use synthetic states with the course inputs zeroed, because inputs 1, 3 and 7 are not logged.
- The stall mechanism is inferred from traces and decoder equations. It is not isolated yet (experiment 1 isolates it).
- Physics symmetry is established by reading code only.
- The source and evidence files used were last modified at 14:29–14:34 local time on 16 December, before the audit. Nothing looked mid-edit.
- Scratch decode scripts: `C:\Users\aiand\AppData\Local\Temp\claude\s\134988772671\scratchpad` (`dec.py`, `t3.py`–`t7.py`).

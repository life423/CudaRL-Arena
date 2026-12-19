# Tadpole Pond false bank stops: audit and recommended next step

Date: 2026-12-18. Main checkout: `C:\Users\aiand\Documents\programming\CudaRL-Arena`. Audit worktree: `.claude\worktrees\tadpole-bank-stop-audit-2026-12-18` (branch `worktree-tadpole-bank-stop-audit-2026-12-18`).

Scope: read-only investigation. No training, PPO, optimizer, physics, contact-threshold, guard, Godot, save, checkpoint or production change. No mouse or keyboard input. The only executed action was a scratch CUDA build in the job directory, which compiles but does not run. Logs are in `tadpole-pond-bank-stop-audit-2026-12-18-outputs/` in this folder and in the main checkout's `claude-audits/`.

Note: `.git/info/exclude` line 9 ignores `*.md`, so this report does not appear in `git status`. It is on disk.

## Bottom line

1. **The local certificate is a plausible conservative bound, but it is not yet shown to be safe.** The arithmetic and envelope constants match the body and pond code on reading. The evidence contains no brute-force ground-truth test of the body against the bed. The existing "independent" audit is a second implementation of the same geometric model, not a check against the real surface.
2. **"False stop" describes only the first moment.** At the 12 rejected poses the conservative bound is 16.8 to 29.5 mm clear. But the 120-second continuations the local certificate allows then run within **0.04 to 13 µm** of the bed or shoreline. Four of the twelve approaches reach minima of 0.04 to 2.5 µm (table below). The swimmer is not being rescued into open water. It is being allowed to skim the bank.
3. **The CUDA warning is real and reproduced** (`src/environment/flexible_tail_clearance.h:222`, warning #221-D). It is harmless in the current local-only test builds, because the value it feeds is read only under `CUDARL_PARALLEL_FORECAST`. It must still be fixed before any integration.
4. **Nothing user-visible changes today.** No production CMake file sets the local flags. The four archived 30-minute swims never come closer than 60 mm to the bank, so the certificate cannot change them. Their unchanged traces show the new code path was not exercised. They do not validate it.
5. **Fixing the 12 approach stops will not by itself deliver whole-pond swimming.** Coverage is 43.91% on the archived 30-minute swims, and those swims never approach the bank. The matched-fork evidence points to chooser decisions as the bottleneck. A looser guard may also teach the chooser to hug the shore, which the project has already said it must avoid.

## Measured facts

| Fact | Evidence |
|---|---|
| Local certificate passes 156/156 synthetic CPU/CUDA cases over the 12 reconstructed states, including overlap refusals and pad-boundary behaviour. | `assets/research-evidence/pond-local-certificate-investigation-v1/geometry.csv` (156 rows, all pass). |
| All 12 formerly stopped approaches ran 120 s with zero faults, 149 decisions and 96,000 accepted substeps each. Zero optimizer updates. | `depth-72/episodes.csv`, `depth-75/`, `depth-80/`; `depth-*/manifest.json`. |
| **Closest approaches are sub-micrometre to micrometre.** Minimum certified local gap per approach, after the 1 µm pad: 0.041 µm (depth 80, mirror south) up to 13.2 µm. Four of the twelve minima are below 2.5 µm. | `outputs/approach-minima.txt`, computed from the three `episodes.csv` files. |
| The global guard's reported gap over those same approaches is −2.78 to −3.10 mm. The global bound is therefore about 3 mm more conservative than the local bound in this region. | `episodes.csv` column `min_broad_gap_mm`. |
| 30-minute archived swims: minimum clearance 60–68 mm; zero faults; 5,760,000 accepted substeps; 43.91% mean coverage, unchanged. | `endurance/summary.json`, `endurance/cases.csv`. |
| The CUDA warning reproduces: `warning #221-D: floating-point value does not fit in required floating-point type` at `flexible_tail_clearance.h(222)`, in `local_bed_check`. The build succeeded (exit 0). The check itself was not run. | `outputs/local_bed_check_build.log`, `outputs/shore-configure.log`. |
| The warning line is `double local=section(head,head,.011,INFINITY);`. It passes `INFINITY` as the initial `best` argument. | `src/environment/flexible_tail_clearance.h:222`. |
| `best` is read only under `CUDARL_PARALLEL_FORECAST` (device builds): lines 193, 202 and 225. Without that flag it is unused. | `src/environment/flexible_tail_clearance.h:190-194`, `:201-203`, `:224-226`. |
| Local certificate flags are compiled into `local_bed_check`, `installed_local_endurance` and `local_certificate_replay`, and into some chooser builds when `CUDARL_DUAL_FORECAST` is on. The production CMake files (root, `tools/pond-flexible-tail-live`, `flexible-tail-preview`, `godot-project`) do not set them. | `tools/pond-shore-root-cause/CMakeLists.txt:25-37`; `tools/pond-flexible-tail-qualification/CMakeLists.txt:34-48`; `tools/pond-flexible-tail-chooser/CMakeLists.txt:316`; repository-wide search. |
| The guard runs once per motor substep of **1.25 ms**, not 20 ms. The 20 ms continuation is 16 substeps. | `src/rl/flexible_tail_motor.h:13`; `tools/pond-shore-root-cause/local-bed-check.cu:53-56`. |
| The global guard and the local bound share one head/tail envelope: head ball 11 mm, tail ball 12 mm. Head ellipsoid half-axes are 10.0/6.4/8.0 mm. Tail rib radius 1.5 mm plus fin span 9.7 mm gives about 11.2 mm from the spine, inside the 12 mm ball. | `src/environment/flexible_tail_clearance.h:37-38`; `src/physics/dynamics.h:43-45` (body 0 = 0.020/0.0064/0.008 m); `src/physics/flexible_tail.h:9-10` and the `rib_radius`/`membrane_span` definitions (about line 40). |
| Bed-bound arithmetic checks out on reading. The edge derivative bound 0.199 equals .066+.070+.063. The flat-radius derivative bound `.5|ax²−az²|/minor³` matches the derivative of 1/h. The shore-to-flat interpolation is monotone and lies above the true curve at both endpoints. | `src/environment/pond_geometry_v1.h:44-46` (edge), `:48-52` (edge derivative); `flexible_tail_clearance.h:58`, `:82-84`. |
| `certify_capsule` refuses on any witness, stack or work-limit failure and returns the earlier, weaker bound. That direction is conservative. | `flexible_tail_clearance.h:122-164` (`:144-149`, `:151`, `:162`). |
| The "independent" audit `shore-geometry-audit.cpp` has its own `segmented_certificate` (`:123`), but it uses the same pond edge function and envelope assumptions. Its `solid_witness` (`:159`, `:178`) is an interval bound from `certify`, not dense surface sampling. | `tools/pond-flexible-tail-qualification/shore-geometry-audit.cpp:119-181`, `:317`. |
| Matched forks: at 3.2 s, all 12 states have at least one alternative request that survives 20 s with the unchanged guard and motor. The installed chooser's argmax stops in every one of those 12 branches. | `assets/research-evidence/pond-matched-bank-forks-v1/README.md:9-11`. |

Naming note: the bank-forecast README calls the audit "independent" (`assets/research-evidence/pond-bank-forecast-clearance-v1/README.md:9`). It is a second implementation of the same model, not an independent measurement.

## Hypotheses (not established)

- **H1 (main risk).** The 1 µm pad is a numerical tolerance, not a safety margin. The physics has no contact model, so the guard is the only protection against the body entering the bed. Swimming within about 1 µm of the bed for up to 120 s is effectively grazing, and nothing verifies it is safe between checks. Tail motion can move the body by tens of micrometres per 1.25 ms substep. The half-timestep check (`local-bed-check.cu:56`) covers only part of this.
- **H2.** The local bound may be loose. The true clearance at those minima could be millimetres larger, in which case the approaches are safe and the bound is the problem. This cannot be settled without ground truth.
- **H3.** Permitting grazing may teach PPO to hug the shore, because a stop is terminal and skimming avoids it. The project has already said permanent shoreline following must not be rewarded (`docs/AI_STATUS.md`, chooser step 4).
- **H4.** The installed appended-16 chooser was probably trained with the global guard, because no build directory in the main checkout defines the local flags for its lineage. This is not confirmed. An earlier compile log in the `.worktrees/minimal-foundation` tree (`build/flexible-tail/long-memory-v1/native/compile-log.txt`) shows the local flags on a training compile, so each checkpoint's build manifest should be checked.
- **H5.** The #221-D warning comes from how the MSVC/CUDA headers define `INFINITY`. I did not check the header definition.

## Recommended next step (one focused study, no training)

**Build a ground-truth clearance oracle and replay the 12 approaches with it.** This is the fastest way to decide between "conservative and safe" and "grazing".

1. **Oracle.** On CPU, in double precision, write a separate tool that does not call `motion_wet_gap_m` or `certify_capsule`. For each substep, sample dense surface points on the actual links produced by `shape()`: the head ellipsoid, and each tail rib cylinder plus fin plate. Evaluate each point against `pond_geometry_v1::sample()` for height, and against the free surface at y = 0. Record the minimum. Also evaluate 8 interpolated states between consecutive substeps to measure the sub-step dip.
2. **Inputs.** The 12 reconstructed rejected snapshots (binary files in `assets/research-evidence/pond-bank-forecast-clearance-v1/depth-*/`), and the 12 120-second replays from the local-certificate episodes (`pond-local-certificate-investigation-v1/depth-*/`), run with the existing replay tool.
3. **Pre-registered decision rules.**
   - R1 (soundness). If any sampled point has an oracle gap below the certificate bound, reject the local certificate outright. Sampling can only falsify the bound, not prove it.
   - R2 (margin). Report the per-approach minimum oracle gap. If every approach has a minimum of at least 2 mm, the local certificate becomes a candidate for integration, pending steps 4 and 5. If any approach has a minimum below 0.1 mm, do not integrate, and escalate.
   - R3 (between). A minimum of 0.1 to 2 mm is not decided here. It goes to the user as a margin-policy question, because changing the guard changes the PPO environment.
4. **Also before any integration.** Replace the `INFINITY` argument with a constant the toolchain accepts. Confirm the warning disappears and the 156/156 result is unchanged on CPU and CUDA. Keep the production DLL on the global guard until then.
5. **Only after R1 and R2 pass.** Replay the four archived 30-minute starts with the local guard (expected to be unchanged), then the Godot native path, then a frozen-chooser evaluation with the local guard on the 12 fixed approaches and on unseen approaches. No training until a margin policy is chosen.

Exit criteria: a written pass or fail under R1 to R3, with the oracle tool, its inputs and its outputs preserved beside this report.

## What would move coverage, after the guard question

The guard question affects 12 approach tests. The coverage problem is in the 30-minute swims, which never reach the bank. The next work item should be the chooser's exit decisions: which request to choose at the 2.4 to 3.2 s decisions where alternatives survive (matched-fork evidence). That decision should be evaluated on frozen policies before any PPO run. Changing the guard and then training would change the environment for the whole study, so the margin decision should come first.

## Not done

- No training, optimizer, physics, guard, threshold, Godot, save or production change.
- `local_bed_check` was built but not run.
- The oracle was not written. It is the proposed next step.
- Only the local flags' presence in CMake and build logs was checked, not each checkpoint's build manifest (H4).
- The `.worktrees/minimal-foundation` tree was read only for its compile log.

# Bounded static validation of local clearance

## Outcome

Both the ordinary and `CUDARL_PARALLEL_FORECAST` CUDA builds passed 288/288 static pose cases each, with zero sampled unsafe positives and zero CPU/CUDA or cross-configuration sign differences. Maximum absolute CPU/GPU clearance difference was 1.12e-16 m. The installed guard, physics, checkpoints and models were not modified. No policy inference, physics integration, PPO or optimizer update occurred. The frozen protocol is `claude-audits/local-certificate-bounded-validation-protocol.md`.

The 12 archived reconstructed rejected worlds produced 288 poses per variant: eight vertical offsets plus 16 independently placed head/tail bed/surface witness cases per world. The witness signed positions were -1 mm, -0.5 micrometre, +0.5 micrometre and +2 micrometres; head surface and tail centerline are actual sampled points. A separate sampled body check evaluated head ellipsoid points and rib/centerline points. In 192 poses at least one sampled physical point was at or within the 1 micrometre pad; none of those was certified positive. Sampling is not a proof that no unsampled point intersects. The +2 micrometre individual witness does not imply the rest of the body is clear; conservative refusals are allowed. Per-pose results: `regular.csv` and `parallel.csv`.

Zero-work proof checks used the 12 original worlds, seven head/segment capsules each, on CPU and GPU in each variant. All 84 per backend per variant returned the exact specified negative earlier bound and `WorkLimit` reason. The `zero_work_pass` column is true on all 288 rows; only the twelve `vertical_0.000000` rows invoke the seven zero-work tests, while other rows are marked true as not applicable. This tests zero-budget refusal, not all possible stack/witness/exhaustion states.

The poses include 54 cases with a nonpositive broad certificate and positive local certificate, and both signs of the broad bound. The closest sampled broad values on each side were -0.00663 mm and +0.0633 mm; they are not an exhaustive near-zero transition sweep. No policy or physical trajectories were run.

Both CUDA builds still report compiler warning #221-D at the `INFINITY` macro expansion (`build-v2.log`). The tested regular/parallel cases give matching signs and are evidence for those cases, not proof the warning is harmless or a resolution for all toolchains. The first harness compilation failed before any cases because device code referenced host pond parameters; `build.log` retains the error. The harness was corrected to pass pond parameters by value and the successful execution inputs were hashed before and after. `hashes-before.json` reflects the earlier failed-build harness; `hashes-execution.json` and `hashes-after.json` bind the corrected run.

## Decision

The bounded checks pass their stated criteria and strengthen evidence for this particular pond and the examined poses. They do not establish a universal floating-point conservative bound, exhaustive grazing or near-zero broad/local transitions, all body geometries, or Godot runtime correctness. The CUDA warning remains open. Keep the production guard unchanged pending resolution of those limitations and separate integration qualification; no training or production adoption is implied.

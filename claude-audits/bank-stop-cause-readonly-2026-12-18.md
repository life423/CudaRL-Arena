# Read-only decision: 12 mirror-capture bank stops

## Worktree and scope

`C:/Users/aiand/Documents/programming/CudaRL-Arena` is `main`, HEAD `e0fb0e5a72e34d9139318a65a15c07bd79c52083`; `.worktrees/minimal-foundation` is `codex/decoder-stall-map-v3` at the same HEAD and was clean when checked. Today's uncommitted reports and tools resolve in the main worktree, not in minimal-foundation. This report treats main's working files as current evidence because those are the actual files used and generated in today's capture; identical HEADs do not make their uncommitted files identical. No studies were rerun for this report.

## Answer and evidence

The immediate cause in all 12 cases is an overly conservative **global clearance guard**, a fourth mechanism outside choices (a), (b), and (c). Each reconstructed rejection was still physically clear: the independent enclosing-capsule lower bound is 16.803–29.450 mm, while the global certificate is slightly negative (`assets/research-evidence/pond-bank-forecast-clearance-v1/README.md:9`; individual bounds `clearance-v2.csv:2-13`). The old guard uses minimum pond radii for the entire body (`src/environment/flexible_tail_clearance.h:20-46`). With an experimental local certificate, the same frozen chooser and motor completed all 12 cases for 120 s (`assets/research-evidence/pond-local-certificate-investigation-v1/README.md:7`). This establishes a false guard stop under the checked geometry, not that the creature would always avoid the bank.

The requested a/b/c classification is **unclear for all 12**, not because the immediate guard failure is unknown, but because those categories ask which behavioral component caused a stop that occurred well before contact. At 3.2 s a different one-decision request survived 20 s in every reconstructed case under the old guard, showing motor 88 can execute some alternatives; this does not prove the installed chooser had adequate predictive inputs, that its intended turn was right, or that motor performance was sufficient for all possible approaches (`assets/research-evidence/pond-matched-bank-forks-v1/README.md:11-17`). The original CSV did not preserve complete world state, so the reconstruction matches logged COM/actions, not independently verified full-state bytes (`.../README.md:5`).

| Depth | Case (phase, side) | Stop s | a/b/c | Evidence |
|---|---|---:|---|---|
|72|8, north original|4.33125|unclear|global bound false stop; 3.2 s alternative survives 20 s; local 120 s pass|
|72|8, south mirror|3.885|unclear|same|
|72|9, north original|3.885|unclear|same|
|72|9, south mirror|4.33125|unclear|same|
|75|8, north original|4.33125|unclear|same|
|75|8, south mirror|3.88625|unclear|same|
|75|9, north original|3.88625|unclear|same|
|75|9, south mirror|4.33125|unclear|same|
|80|8, north original|4.33375|unclear|same|
|80|8, south mirror|3.88875|unclear|same|
|80|9, north original|3.88875|unclear|same|
|80|9, south mirror|4.33375|unclear|same|

Per-case stop times and outcomes: `assets/research-evidence/pond-flexible-tail-mirror-inference-v1/data-v9/depth-{72,75,80}/episodes.csv:2-9`; local passes `assets/research-evidence/pond-local-certificate-investigation-v1/depth-{72,75,80}/episodes.csv:2-5`; individual 3.2 s alternatives `assets/research-evidence/pond-matched-bank-forks-v1/depth-{72,75,80}/branches.csv`. Bank normal agreed with finite differences over 720 static poses, but this is not a timing or all-geometry guarantee (`assets/research-evidence/pond-bank-observation-audit-v1/README.md:5-7`). The first 24 counterfactual decisions reversed turn direction under reflected observations (`assets/research-evidence/pond-flexible-tail-mirror-inference-v1/data-v9/ANALYSIS.md:33-40`); this does not prove global policy symmetry. The four 30-minute paths share net winding direction; a state-distribution explanation for the action skew remains a hypothesis (`assets/research-evidence/pond-bank-observation-audit-v1/README.md:19-21`).

## One proposed next step: independent certificate review

**Change:** nothing to observations, reward, curriculum, motor or runtime yet. Perform one bounded read-only engineering review of the existing local certificate, especially bounds, fallback on exhausted proof budget, CPU/CUDA compilation warning and the 1 micrometre pad. Compare implementation and existing `geometry.csv` controls with the independent enclosure checks. Do not run simulation or training in this step.

**Pass, predetermined:** reviewer can trace an explicit conservative bound over every head and tail capsule, confirm every inconclusive or exhausted path refuses clearance, confirm the existing 1 micrometre pad and radii are retained, account for CUDA warning #221-D without assuming it harmless, and reproduce the recorded 156/156 classifications by reading the saved results. **Fail/indeterminate:** any missing argument, unaccounted warning, contradictory recorded case, or dependency on an unchecked assumption. A pass permits designing a separately approved runtime validation, not adopting the certificate.

**Cost:** approximately 1–2 hours of engineering review, no simulation or GPU time. Create one new report under `claude-audits/`; no existing project files touched. **Not proved:** safety on all poses or hardware, physical contact absence beyond observed states, Godot integration, whole-pond coverage, adaptation, or indefinite swimming.

**Long-term contribution:** an accurately conservative physical boundary makes aquatic training data and later user-interaction feedback more trustworthy, so a learned creature need not optimize around spurious stops. A sound geometry interface can also inform later limbs and bank exit, while those capabilities need their own body/contact validation. The existing four 30-minute runs still average only 43.91% individual coverage, so broader exploration remains open (`assets/research-evidence/pond-local-certificate-investigation-v1/README.md:9`).

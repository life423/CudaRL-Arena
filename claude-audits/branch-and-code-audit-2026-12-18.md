# Branch and code audit (read-only)

Date: 2026-12-18. Reviewer: Claude. Read-only: no builds, runs, edits to project files, or git state changes. The only files written are this report and `clearance-certificate-review-2026-12-18.md` beside it. Findings are ranked by severity. Each one says whether it is **measured** (read from the repo or git) or a **hypothesis**.

**Scope, honestly stated.** About 51,000 lines of C++/CUDA/GDScript are tracked under `src/`, `tools/`, `tests/` and the Godot projects. I read the safety-critical and learning-critical paths line by line: clearance certificate, pond geometry, body shape, substep guard, bank observation, rate-chooser observation modes, PPO math, the Godot live bridge and the build files. I surveyed the rest by structure, grep and build wiring. I did not review all 54 tool directories line by line.

## How the two branches relate (measured)

- `main` (main checkout) and `codex/decoder-stall-map-v3` (`.worktrees\minimal-foundation`) point at **the same commit, `e0fb0e5a`**. The minimal-foundation worktree is clean. The only difference between the "two branches" is the **uncommitted work in the main checkout**: modified `docs/AI_STATUS.md` (+29 lines) and `tools/pond-flexible-tail-qualification/CMakeLists.txt` (+32 lines), plus 6 new tool sources, 1 script, 5 new evidence folders and `claude-audits/`.
- **Current = the main checkout's working files.** They hold all of today's evidence. Nothing in minimal-foundation is newer.
- `main` is **11 commits ahead of `origin/main`** (`fdff8fa6`, the PR #24 merge). Ten of those are on `origin/codex/episodic-bank-ppo`. **The newest commit `e0fb0e5a` is on no remote**, and neither is today's uncommitted work.
- There are 13 worktrees in total. One is a **locked** Claude worktree, `worktree-tadpole-bank-stop-audit-2026-12-18` at `eb5ac765`. It branches from `fdff8fa6` (11 behind main) and adds only the earlier audit report and logs. Do not merge it wholesale. Several others sit on old bases (two on baseline `e5e9bd1d`).

## High severity

**H1. Today's work is unprotected and sits on `main` (measured).** `AGENTS.md` says to work only in the minimal-foundation worktree and to keep main merges separate. Today's evidence, tools and doc edits exist only as uncommitted files in the main checkout, and the latest commit is local-only. A disk problem, a `git clean`, or a commit made from the wrong worktree would lose or misplace them.
→ Commit them onto the feature branch (or a new one) and push. This needs your go-ahead.

**H2. Five new evidence READMEs would be silently left out of any commit (measured).** `.git/info/exclude:9` ignores every `*.md` except the root README. Older READMEs were force-added. Today's are ignored: `pond-bank-forecast-clearance-v1/README.md`, `pond-bank-observation-audit-v1/README.md`, `pond-flexible-tail-mirror-inference-v1/data-v9/ANALYSIS.md`, `pond-local-certificate-investigation-v1/README.md`, `pond-matched-bank-forks-v1/README.md` (plus the `claude-audits` notes). A plain `git add` of those folders would commit the data without its explanation, while `AGENTS.md` tells agents to read exactly these files.
→ Force-add them deliberately (`git add -f`) or narrow the exclude rule.

**H3. Conflicting standing direction about training (measured).** The uncommitted `docs/AI_STATUS.md:80` says "The user now authorizes planning and training when justified." Your handoff today says no training until the local clearance question is understood. An agent that reads AI_STATUS first, as `AGENTS.md` instructs, could start a study.
→ Reword before committing.

**H4. The 12/12 local-certificate passes ran with out-of-distribution chooser inputs (mechanism measured; impact is hypothesis).** See the certificate review, open item 2. The installed chooser's bank inputs always use the global bound (`src/rl/flexible_tail_bank_observation.h:29`, `:42`, `:67`). That bound stayed at −2.8 to −3.1 mm throughout those runs, so the inputs left the range seen in training. Changing the guard therefore also changes what the policy experiences, and no integration or training plan should treat it as a guard-only change.

## Medium severity

**M1. Build identity does not record which clearance guard was used (measured).** `tools/pond-flexible-tail-chooser/CMakeLists.txt:140` builds `rate_identity` without the guard or forecast flags. `:316` switches the local certificate on with `CUDARL_DUAL_FORECAST`. So a checkpoint or evidence run cannot prove whether it trained or evaluated under the global or the local guard (the earlier audit's H4 stays unconfirmable). This matters for the project's own provenance rules.

**M2. Research tools build without warnings-as-errors (measured).** The root build uses `/W4 /WX` and `--Werror=all-warnings` (`CMakeLists.txt:11-30`), and so does the Godot live extension (`tools/pond-flexible-tail-live/CMakeLists.txt` `/W4 /WX`). The chooser, qualification and shore-root-cause tool builds do not, and the build log shows `/W1`. That is how #221-D survived, at `src/environment/flexible_tail_clearance.h:222`, `tools/pond-flexible-tail-chooser/clearance-prefetch.cuh:27` and `moment-observation-check.cpp:36`.

**M3. The current product code has no permanent tests (measured).** `foundation_tests` (`CMakeLists.txt:114-125`) covers physics, MLP, Adam, GEMM, PPO, checkpoints and the old motor. `git grep` finds no reference to `flexible_tail` or `pond_geometry` under `tests/`. The clearance certificate, rate chooser, bank observation, motor-88 inference path and Godot live bridge are validated only by one-off evidence executables in `tools/` (54 directories). For a portfolio, and to protect motor 88 and the installed chooser from regressions, a small permanent suite matters more than another study. Candidates: certificate oracle, observation mirror symmetry, CPU/CUDA parity on a fixed pose set, and checkpoint load/round-trip of the installed files.

**M4. Repository weight hides the code (measured; how to present it is your call).** 28,261 tracked files, of which 27,361 are under `assets/`. About 716 MiB packed plus loose. An employer browsing the repo meets evidence data before code. Do not delete anything. Later options are Git LFS, release archives, or a top-level `ARCHITECTURE.md` and a curated `src/` tour.

**M5. Worktree sprawl (measured).** 13 worktrees, several at old bases, one locked. This raises the chance of an agent reading or committing in the wrong tree, which happened today: the coordinator first assumed minimal-foundation held today's work.

## Low severity

- **L1.** In the uncommitted `tools/pond-flexible-tail-qualification/CMakeLists.txt` diff, the new targets are inserted between `add_executable(shore_decision_capture …)` and its `target_link_libraries` (harmless but confusing). `mirror_inference_capture` lacks `EXCLUDE_FROM_ALL`, unlike its siblings, so it joins the default build.
- **L2.** The safety-critical header packs logic densely onto single lines (`flexible_tail_clearance.h:122-164`), which makes review harder than it needs to be.
- **L3.** The guard samples poses at substep ends only (`src/rl/flexible_tail_transition.h:103-116`). It is likely covered by envelope slack (hypothesis; see the certificate review).
- **L4.** The earlier Claude audit's "skims within 0.04 µm" headline is overstated. That is the envelope margin, and the modeled body has at least about 1 mm (head) or 5.6 mm (tail) more.

## Correct and solid (measured, worth keeping visible)

- **PPO math** (`src/rl/ppo_math.h`): max-shifted log-softmax (`:19-26`); GAE stops at episode ends and bootstraps time limits from the final value (`:101-104`), matching the November 25 time-limit correction; the clipped-surrogate gradient is zero when clipped (`:145`); the entropy gradient `c·p(log p + H)` is correct (`:150`); the Feistel permutation gives sort-free minibatches (`:49-84`).
- **Clearance certificate:** sound lower bound per pose; every exhaustion path refuses (full detail in the certificate review).
- **Godot live bridge** (`src/godot/flexible_tail_live.cpp`): validates the gait, motor, start and pond bindings before loading (`:202-207`); faults on non-finite chooser output (`:272`); keeps the evaluator's 80 ms cadence regardless of frame rate (`:277-279`); CPU-only with the global guard; no local-certificate flags (`tools/pond-flexible-tail-live/CMakeLists.txt:36`).
- **Separation:** physics has no Godot, learner or CUDA dependency (`CMakeLists.txt:32-35`); checkpoint formats are explicit.

## Judged against your goals

- **Portfolio credibility:** the native PPO and CUDA core is real and the math is right. The weak points a reviewer will notice are missing permanent tests for the flagship code (M3), repo weight (M4) and loose build provenance (M1, M2). All are fixable without restarting anything.
- **Dependable whole-pond swimming at depth:** the immediate blocker is that the global guard gives false stops. The local certificate is sound per pose. Adopting it changes the policy's inputs (H4), so the next real gain comes from a consistent guard plus observation, then a separately approved PPO study. Coverage is still 43.91%.
- **Real-time adaptation, legs and land:** there is no code for these yet, which is expected. A geometry and clearance layer that is tested and tagged with build flags is the reusable piece that later limb and bank-exit work will need. The current certificate is specific to the water and has no contact model. Leaving the water will need a genuine contact model, not an extension of this guard.

## Recommended order (each step needs your approval)

1. Protect today's work: move it to the feature branch, force-add the five READMEs, fix the AI_STATUS training sentence, push (H1–H3).
2. Hygiene with no behavior change: replace the `INFINITY` sentinel at three sites, add guard flags to the build identity, use warnings-as-errors in the tool builds (M1, M2).
3. Add the certificate oracle as a permanent test, plus a few regression tests around the installed chooser and motor 88 (M3).
4. Only then decide on the guard and observation together (H4) and preregister any PPO study.

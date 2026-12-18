# Local clearance certificate: read-only engineering review

Date: 2026-12-18. Reviewer: Claude, read-only. Requested by Andrew as the "proposed next step" in `claude-audits/bank-stop-cause-readonly-2026-12-18.md`.

**Tree.** `C:\Users\aiand\Documents\programming\CudaRL-Arena` (branch `main`, HEAD `e0fb0e5a`). `.worktrees\minimal-foundation` (`codex/decoder-stall-map-v3`) is the same commit and is clean. The certificate source `src/environment/flexible_tail_clearance.h` is committed and identical in both. Today's evidence folders exist only as uncommitted files in the main checkout, so this review uses the main checkout.

**What I did.** I read the code and the saved CSVs. I built nothing, ran nothing, and edited no project file. The only file I wrote is this report. I also read the Windows SDK header that defines `INFINITY`.

## Verdict

| # | Check | Verdict |
|---|---|---|
| 1 | Conservative bound covers every body part (head and all 6 tail links) | **PASS** (by reading; pose-only, see limits) |
| 2 | Every inconclusive, exhausted or invalid path refuses clearance | **PASS** |
| 3 | 1 µm pad and 11 mm / 12 mm envelope radii retained | **PASS** |
| 4 | CUDA warning #221-D accounted for | **ACCOUNTED: harmless for current results, must fix before integration** |
| 5 | Saved 156/156 results agree with the code and with the other geometry evidence | **PASS**, with one provenance gap |
| — | Runtime safety of switching the guard | **INDETERMINATE** (not answerable by static review; three open items below) |

A pass here means the certificate is a sound lower bound **for a single pose** under the modeled body and pond. It does not prove safety between substeps, on all poses, on other hardware, or in Godot.

## 1. Every capsule is covered by a conservative bound — PASS

**Envelope contains the modeled body (measured from code).**
- Head: ellipsoid half-axes 10.0 / 6.4 / 8.0 mm (`src/physics/dynamics.h:44`, `src/physics/flexible_tail.h:63`). The envelope is an 11 mm ball centered on the head (`flexible_tail_clearance.h:37`, `:222`). Slack is at least 1.0 mm in every direction.
- Tail: 6 rigid straight links between spine points (`flexible_tail.h:9`, `:89-91`). Each link has a rib of radius at most 1.5 mm and a fin whose total height is `2r+span` (`flexible_tail.h:38-39`, `:78`, `:150-152`), so it reaches at most 1.5 + 4.85 = 6.35 mm from the spine. The envelope is a 12 mm capsule per link (`:38`, `:227`). Slack is at least 5.6 mm. The earlier audit read the fin as reaching `r+span` = 11.2 mm. That reading is also inside 12 mm, with 0.8 mm slack.

**Bed bound is monotone and conservative (traced by hand).**
- Bed height on the slope is `floor·(1−q(t))` with `t = (R−F)/(E−F)` in normalized radius, where R = radius, E = edge factor, F = flat-bed boundary (`pond_geometry_v1.h:91`, `:105-109`). With `floor < 0`, height rises with t. t rises with R and falls with E and F whenever R ≤ E. So using max R, min E and min F gives an upper bound on bed height. All three bounds do exactly that:
  - Global: `submerged_gap_m` (`clearance.h:21-47`), refuses when `far ≥ 0.955` (`:39`).
  - Per-link sector: `capsule_wet_gap` (`:52-69`). The disk `cap + ½|b−a|` contains the projected capsule. The local rim uses `edge(θ) − 0.199·asin(disk/D)`, and 0.199 = 0.066+0.070+0.063 bounds `|edge'|` (`pond_geometry_v1.h:44-49`). Refuses when `far ≥ rim` (`:64`).
  - Rectangle bound: `rectangle_bed_upper` (`:73-90`). The flat-boundary slope bound `½|ax²−az²|/min³` (`:82`) matches the derivative of `1/hypot(c·ax, s·az)`, because |cs| ≤ ½. Returns +1 m, which forces refusal, outside the wet sector (`:87`).
- Footprint (`:95-114`): 4 balls of radius `r + L/8` cover the capsule (`:99-100`). The 4×4 squares cover each ball's footprint. Each square uses the lowest point of the ball over that square (`:106-109`). The surface test uses the original radius (`:101`). Conservative.
- Subdivision proof (`:122-164`): the capsule's lower boundary is the union of lower hemispheres along the centerline, and the bed is a height field, so covering (t,u,v) ∈ [0,1]×[−1,1]² with `u²+v² ≤ 1` is complete. Each patch's lower y (`:141`) and horizontal rectangle (`:139-140`) are correct bounds. The result is used only when every patch is proven (`:163`).

## 2. Refusal on exhaustion or doubt — PASS

Each non-proof exit returns `earlier`, the already-valid footprint or sector bound. That bound is ≤ 0 whenever the proof runs (`:214`), so the substep guard rejects it (`src/rl/flexible_tail_transition.h:111-116`):
- Surface pad violated (`:129`)
- Witness point at or below bed+pad, or invalid ground (`:146-148`)
- Stack of 48 exceeded (`:151`)
- 8192-visit budget exhausted (`:162-163`)

Invalid parameters or non-finite poses return −1 (`:24`, `:177-178`). The CUDA-only early exits (`:193`, `:202`, `:225`) return values identical to the full computation, because refinement can only raise a section bound and `local` only falls. A double→float cast of a positive bound stays positive or becomes 0, and 0 is rejected (`transition.h:111-113`).

## 3. Pad and radii retained — PASS

The 1e-6 m pad is subtracted in all four bounds (`:46`, `:68`, `:113`, `:125/141`). The radii are 0.011 and 0.012 in both the global and local paths (`:37-38`, `:222`, `:227`). The global bound is still the fast path, and the local result is `fmax(broad, local)` (`:229`).

## 4. CUDA warning #221-D — accounted for, fix before integration

- **Cause (measured).** Windows SDK 10.0.26100 defines `INFINITY` as `((float)(_HUGE_ENUF))` with `_HUGE_ENUF = 1e+300` (`C:\Program Files (x86)\Windows Kits\10\Include\10.0.26100.0\ucrt\corecrt_math.h:90-94`). Converting an out-of-range double to float is undefined behavior in standard C++, and nvcc flags it. The earlier audit left this as hypothesis H5. It is now settled.
- **Effect on results (by reading).** The value is only the initial `best` sentinel for the head section (`:222`), and it is read only under `CUDARL_PARALLEL_FORECAST` on the device (`:190-194`, `:201-203`). Any value of at least about 0.2 m produces identical output, and the plausible compiled results (+inf or FLT_MAX) both qualify. The 156-case run and the 120 s replays did not use `PARALLEL_FORECAST`.
- **Missed by the earlier audit.** The same macro appears in the training-collector scratch path `tools/pond-flexible-tail-chooser/clearance-prefetch.cuh:27` and in host-only `tools/pond-flexible-tail-chooser/moment-observation-check.cpp:36`.
- **Fix (proposed, not applied).** Replace the macro with a double sentinel such as `1e300` or `1.0` (metres) at all three sites. Rebuild with warnings as errors and confirm 156/156 is unchanged.

## 5. Saved results vs code — PASS, one provenance gap

- `geometry.csv`: 156 rows, all `pass=1`. That is 12 states × 13 cases, and the 13th case type (`surface_pad_*`) exists only when `CUDARL_CERTIFY_CAPSULE` is defined (`tools/pond-shore-root-cause/local-bed-check.cu:72-87`), so the run had the proof enabled.
- At the 12 rejected states the native local bound is **6.83–20.05 mm**. These values equal the `segmented_local_lo_mm` column of `pond-bank-forecast-clearance-v1/clearance-v2.csv` to every digit, so that column is the same code, not an independent check. The genuinely separate capsule bound (16.80–29.45 mm) is larger in all 12 rows. The ordering is consistent: native is the looser of two lower bounds. The alternating 7 mm / 20 mm pattern shows the native bound's slack varies by about 10 mm between mirror pairs.
- **Gap.** `local_bed_check` builds with only `CUDARL_LOCAL_WET_CLEARANCE` by default, and footprint and proof are CMake options (`tools/pond-shore-root-cause/CMakeLists.txt:25-37`). The evidence folder has no build log, so whether `CUDARL_LOCAL_CAPSULE_FOOTPRINT` was on for the 156 run is not recorded. Without it, `CERTIFY_CAPSULE` is a no-op (nested `#ifdef`, `:189-219`). The earlier audit's warning-reproduction build used the default flags, a different configuration from the evidence run.

## Correction to the earlier audit (`eb5ac765`, locked worktree)

Its headline says the 120 s continuations "skim the bank within 0.04–13 µm" (minimum `depth-80/episodes.csv` row 3: 0.0000407 mm). **That margin belongs to the 11/12 mm envelope, not the body.** At the same substeps the modeled body was at least about 1 mm (head) or 5.6 mm (tail) from the modeled bed, by the slack shown in item 1. The true envelope gap may also be larger, since the native bound runs about 10 mm loose at the rejected states. "Grazing at a micrometre" is therefore not supported. A real ~1 mm minimum body clearance remains possible and should be measured.

## What remains INDETERMINATE (facts vs hypotheses)

1. **Between-substep motion (hypothesis, likely fine).** The guard checks poses only at 1.25 ms substep ends (`transition.h:103-116`). There is no swept check and no contact model. For the body to enter the bed between checks, a head point would need more than about 800 mm/s, or a tail point more than about 4.5 m/s. Plausible speeds are around 10 mm/s at the head and around 0.1 m/s at the tail tip, but these are not measured here.
2. **Installed chooser sees out-of-distribution inputs under the local guard (measured mechanism; impact is hypothesis).** The installed appended-16 chooser's bank inputs always use the *global* bound (`src/rl/flexible_tail_bank_observation.h:29`, `:42`, `:67`; local inputs only in mode 6, `src/rl/flexible_tail_rate_chooser.h:306`). During the 120 s passes the global gap was −2.78 to −3.10 mm (`episodes.csv`). So `CertifiedGap` went negative and the transport range collapsed to 0 (`bank_observation.h:42`, `:103-104`), values a policy trained under the global guard never saw. The 12/12 passes are survival under unusual inputs, not evidence of as-trained behavior.
3. **Test coverage of the proof.** The 156 cases test refusal at clear overlaps (witnesses at the tail *spine tip* and head bottom, `local-bed-check.cu:37-69`) and the free-surface pad. No case places the real body surface slightly *above* a curved bed, and no dense-sampling oracle checks the bound against `shape()` link surfaces. Soundness rests on this hand review.

## Recommended next steps (need your approval; nothing done)

1. **Small code hygiene (no behavior change):** replace `INFINITY` at the three sites. Make the guard flags part of the build identity string (`tools/pond-flexible-tail-chooser/CMakeLists.txt:140` omits `LOCAL_WET_CLEARANCE`, which `:316` sets). Record the build flags beside each evidence run.
2. **Oracle check on saved poses (CPU, no training):** sample the modeled body surfaces from `shape()` densely against `pond_geometry_v1::sample()` and the free surface for the 12 saved snapshots. Then, if a replay run is approved, do the same for each substep of the 12 × 120 s replays and record the per-substep displacement of head and tail points. Pass: no sampled point below the certified bound (soundness), and the measured per-substep displacement is under the envelope slack. Make it a permanent test in `tests/`.
3. **Before any integration or training:** decide how the observation and the guard stay consistent. Either keep the chooser's inputs on the bound it was trained with, or retrain with the local inputs (mode 6 already exists) in a separately approved study.

**Not proved by this review:** safety between substeps, all poses or hardware, the Godot path (the live extension still compiles the global guard: `tools/pond-flexible-tail-live/CMakeLists.txt:36`), whole-pond coverage (still 43.91%), or indefinite swimming.

# What the native shoreline stops mean

All **26 first rejected substeps** were clear of the native terrain. These include all six fixed failures for each policy, nine unseen clearance stops for +8 and five for update 128. Some rows describe the same trajectory under both policies. The two other unseen update-128 misses were evaluation failures without a clearance stop.

| First rejected substeps | Number | Active native lower bound | Coarse capsules tested against the local bed, certified minimum at least | Oriented head and whole-tail enclosure, certified minimum at least |
|---|---:|---:|---:|---:|
| Fixed, both policies | 12 | −0.037 to −0.007 mm | 16.80–17.49 mm | 32.84–33.69 mm |
| Unseen, both policies | 14 | −0.040 to −0.005 mm | 19.23–37.69 mm | 26.97–50.09 mm |

The positive ranges give the smallest and largest **lower bounds** across stops. The metric measures vertical wet clearance, taking the minimum over the body and the bed or water surface. At +8's 80 mm positive-direction fixed stop, the native output was −0.03669 mm. The local capsule calculation put the oversized envelope between 16.803 and 16.884 mm clear. Native body geometry, bounded below by oriented section enclosures and above by a material witness, was between **32.837 and 36.757 mm clear**. These are instantaneous measurements. The next second of motion beyond a guard remains unobserved. [Per-pose data](stops.csv)

## Physical and numerical causes

The active fully submerged model rejects a substep if the computed signed gap is at or below zero. It pads the result by **one micrometre**. It constructs a head ball of radius 11 mm and tail capsules of radius 12 mm, uses the most outward radius and the lowest vertical point anywhere on the body, and evaluates the bed using the smallest possible shoreline radius (0.955) in all directions. The local shoreline factor at these poses was 0.976–1.042. This proves clearance quickly when the result is positive. A negative bound can arise while every part of the swimmer is still clear. This runtime has no bank-contact response that could confirm a strike at the stop. [Active certificate](../../../../src/environment/flexible_tail_clearance.h) · [Physical integration and guard](../../../../src/rl/flexible_tail_transition.h)

Each stored full world contains the proposed body after its terminal 1.25 ms integration step. The check recomputes the snapshot from this body, verifies the original nonpositive bound, and requires exactly one more attempted than accepted substep. A cached visual/control pose can correspond to an earlier accepted control. Every source state and its digest is retained. [State manifest](inputs.json)

The independent calculation brackets the minimum vertical gap on the curved, angular bed for the entire sphere/capsule surface, including the tail between stations. A second enclosure uses the oriented native ellipsoid and a conservative box around each tapered rib and membrane. It verifies an upper bound from actual head and rib material. The interval width for each *enclosure minimum* is at most 0.08 mm. The bracket for the actual cutaway body can be wider because an oriented box encloses additional water. The renderer's interpolated decorative mesh is separate from these physical dimensions. [Native body geometry](../../../../src/physics/flexible_tail.h) · [Local bed geometry](../../../../src/environment/pond_geometry_v1.h)

Subdivision bounds the effect of each unsampled surface patch on clearance. In normalized pond coordinates the bank interpolation is `t = (ρ − F)/(S − F)`, where F is the flat ellipse and S the angular shoreline. The bound uses the maximum slope of quintic smoothstep (1.875), a maximum shoreline angular derivative of 0.199, an analytic bound on the derivative of F, and the minimum physical pond axis. It checks that each entire surface lies within the wet domain, and includes a 0.0002 mm arithmetic allowance. The five analytic controls cover an ellipsoid, rectangle, barrel, bed penetration and a free-surface breach. [Certificate implementation](../../../../tools/pond-flexible-tail-qualification/shore-geometry-audit.cpp)

## Smallest correction to evaluate

Keep the existing broad positive certificate and the strict positive-gap acceptance criterion. When that certificate is inconclusive, check each of the same occupied capsules against a conservative lower bound on the shoreline radius over its actual angular extent. A capsule projecting to a normalized disk of radius r about a center at distance d > r spans at most `asin(r/d)` on either side of its bearing. Subtracting 0.199 times that angle from the local shore factor bounds the entire disk, retaining the original global lower bound and one-micrometre pad. No body, bank, or action is moved by this query.

Splitting the body by segment while keeping the global shore radius alone certifies **1/26** stops. Adding the local angular bound certifies **26/26**, with a conservative **5.64–23.95 mm** remaining. In 26 additional synthetic irregular-slope controls, a radial translation placed a known point on the head 1 mm inside the physical bed. All 26 were rejected by both the old and proposed certificates. These test placements change no native trajectory. They provide realistic negative controls for this geometry query. [Inputs, binary binding, wall time and controls](receipt.json)

This proposed local check was evaluated offline only. A separately versioned runtime change would need the same contact, CPU/CUDA parity, near-tangent, timestep and full navigation qualification, including comparison to the independent surface bounds. An inconclusive local bound should retain the native stop or invoke a further conservative narrow check. True contact, grounding and what either chooser would do after these 26 instants have not been simulated.

## All-action trajectory clearances at the 3.2-second decision

Fork each of the two 80 mm candidate worlds at control 160 into all 15 native requests. Hold the chosen request for 24 seconds or until the existing guard stops the branch. At every attempted substep, including the rejected state, evaluate the angular-segment certificate for the whole body and material witnesses from the head and tail. The minimum of the lower bounds and the minimum of the witnesses enclose the physical minimum over the observed *discrete* poses. A censored branch ends at its original guard and supplies no physical clearance evidence for the remainder of the 24 seconds. [All 30 paired forecasts and physical intervals](held-80mm-c160.csv)

| Start and example request | Predicted minimum over 24 s | Minimum through original guard or 24 s, independent physical lower bound | Outcome |
|---|---:|---:|---|
| Phase 8, straighten at 6 mm/s | −4.29 mm | 8.80 mm | Completed 24 s |
| Phase 8, straighten at 8 mm/s | −3.82 mm | 7.90 mm | Completed 24 s |
| Phase 9, straighten at 6 mm/s | +13.81 mm | 7.12 mm | Completed 24 s |
| Phase 9, selected +8°/s at 8 mm/s | +6.24 mm | 6.83 mm | Censored after 551 accepted substeps (0.689 s) |

All thirty matched the full CPU action comparison on fault and accepted duration, within 0.000001 mm on the native minimum. The predictor missed the two complete phase-8 straight branches. A positive forecast followed by an early native rejection has a known discrepancy against the native guard; it still has an unknown physical outcome at 24 s. The supplementary measurement ran 159,021 attempted native substeps, plus an identical repeat to verify output determinism. [Execution and input binding](held-receipt.json)

## All 229 critical decision states

The same measurement covered all 15 constant requests at each fixed, unseen and stall decision. Every replay matched the independent native CPU fork on its accepted substeps, attempted substeps and stop reason. The largest difference in reported native minimum was 0.0000018 mm across 34,294,703 attempted substeps. [Joined results and world hashes](held-comparison.json)

| Suite | Decisions | Held requests | Completed 24 s | Stopped by native clearance | Predicted nonpositive but finished physically clear | Lowest physical bound through observed interval |
|---|---:|---:|---:|---:|---:|---:|
| Fixed | 54 | 810 | 159 | 651 | 45 | 6.77 mm |
| Unseen | 148 | 2,220 | 417 | 1,803 | 115 | 5.02 mm |
| Parent prolonged stalls | 27 | 405 | 405 | 0 | 38 | 13.48 mm |

Every observed path stayed physically clear at the sampled native substeps. Of the 2,454 truncated paths, 591 had positive forecasts. The unchanged guard prevented measuring their eventual physical clearance at 24 seconds. Completing the held interval measures clearance and includes trajectories that fail independent stall or exploration requirements. Wall time was 32.08 seconds for 3,030 fixed/unseen replays and 6.37 seconds for 405 stall replays, including writing and snapshot handling for those batches. [Fixed forks](held-fixed.csv) · [Unseen forks](held-unseen.csv) · [Stall forks](held-stalls.csv)

## Reproduce from the minimal-foundation worktree

```powershell
$build='build/flexible-tail/shore-root-cause-v1/geometry-build'
$evidence='assets/research-evidence/pond-flexible-tail-shore-root-cause-v1/clearance'
cmake -S tools/pond-flexible-tail-qualification -B $build -G 'Visual Studio 17 2022' -A x64
cmake --build $build --config Release --target shore_geometry_audit
$exe="$build/Release/shore_geometry_audit.exe"
& $exe --self-test
$states=Get-Content "$evidence/inputs.json" -Raw | ConvertFrom-Json
foreach($s in $states){if((Get-FileHash $s.archive).Hash -ne $s.sha256){throw $s.archive}}
& $exe "$build/reproduced-stops.csv" @($states.archive)
& $exe --held flexible-tail-preview/live_data/fitted-gait.bin flexible-tail-preview/live_data/exploration-motor-88.bin "$build/reproduced-held.csv" "$evidence/states/candidate-80/phase8-c160.bin" "$evidence/states/candidate-80/phase9-c160.bin"
node tools/pond-flexible-tail-qualification/score-physical-forks.mjs
```

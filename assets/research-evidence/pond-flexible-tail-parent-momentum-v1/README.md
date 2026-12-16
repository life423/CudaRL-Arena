# Parent momentum audit, December 15, 2026

**Closed with zero training.** The two earlier pilots used the full 24,576 decisions per pass. Adam's carried first moment drove most of the early choice changes, including the 75 mm speed flip. The two studies used the same original optimizer and worlds, so these are paired results on one seed.

## Frozen physical replay

The first decision at 0.8 s had the same pose in each replay. Both pilots chose +8°/s. Positive margins favor 8 mm/s over 6 mm/s. The native evaluator ran every following decision with each frozen diagnostic policy.

| Variant | Original reward margin | Added approach credit margin | Requested speed | 75 mm counterclockwise outcome in both pilots |
|---|---:|---:|---:|---|
| Parent | +0.000490 | +0.000490 | 8 mm/s | Finished 120 s |
| Actual pass 2 | −0.000372 | −0.000390 | 6 mm/s | Clearance stop at 16.935 s |
| Only inherited first moment over both passes | −0.000393 | −0.000393 | 6 mm/s | Clearance stop at 17.874 s |
| Remove parent carry over both passes | +0.000512 | +0.000494 | 8 mm/s | Finished 120 s |
| Remove only the parent part at pass 2 from actual pass 1 | +0.000046 | +0.000028 | 8 mm/s | Finished 120 s |

[Original reward replays](sequence-ppo/replay75.json) · [Approach credit replays](approach-credit/replay75.json) · [Original arithmetic](sequence-ppo/arithmetic.json) · [Approach arithmetic](approach-credit/arithmetic.json)

At pass k, the inherited contribution to Adam's first moment is β₁^k × m₀. The complementary contribution is the recorded mₖ minus this quantity. Both use each pass's saved second moment, bias correction ages, epsilon and learning rate. The last-pass-only test preserves the exact step-one weights and step-two gradient. Removing all prior momentum at pass 2 would also remove part of the new first pass. The reconstructed full actor matched the saved actor byte for byte in all four cases. These variants isolate the recorded update. A new training run would recalculate its second gradient after the modified first pass and could produce different results.

## Beyond the failure

Native CPU inference matched the parent's CUDA greedy choice on all 24,576 recorded training observations. Both studies changed 81 choices after one pass and 164 after two passes. Parent momentum alone reproduced 69/81 and 128/164 respectively. Removing parent carry prevented 129/164 of the second-pass flips under the original reward and 128/164 under the added reward. Each removal also introduced four changes. These counts measure sensitivity on fixed inputs. A flip can help or hurt. One second-pass approach-credit observation was within twice the measured CPU/CUDA score discrepancy.

[Original observations](sequence-ppo/observations-2.json) · [Approach observations](approach-credit/observations-2.json) · [Split study](../pond-flexible-tail-split-chooser-v1/README.md)

The split study trained new output weights with fresh actor Adam states in both arms. Its combined control also failed the 75 mm start. Resetting all Adam state changes the scaling of gradients and freezing the underlying features changes which weights can move. The historical first moment cannot explain every failure. No deployed optimizer or policy changed.

## Recheck

Run `node --test tools/pond-flexible-tail-qualification/parent-momentum-audit.test.mjs` for the saved checks. The [replay script](../../../tools/pond-flexible-tail-qualification/parent-momentum-audit.mjs) requires the native request-diagnostic-v1 evaluator and refuses to overwrite this archive. Each of the 22 native evaluations finished under a 20 s process timeout. Motor 88 and the installed bundle passed the hash checks.

The [native comparator](../../../tools/pond-flexible-tail-chooser/moment-observation-check.cpp) takes the decompressed [baseline trace](baseline-trace.bin.gz), the parent actor, the recorded actor, the without and only actors, and a fresh JSON output path. The source trace hash is recorded under baseline in [runs.json](../pond-flexible-tail-collector-profile-v1/runs.json). Use the v9 dual-forecast, shore-practice configuration with the generated habitat header and link src/core/checkpoint.cpp. All diagnostic actors and the evaluation fixtures must stay out of training, model selection and deployment.

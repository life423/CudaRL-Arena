# Shoreline decision replay plan

1. From the held-out 75 mm counterclockwise approach, compare the one-step chooser's successful greedy trace with its lowest-numbered failed sampled trace following the same initial 8 mm/s request. Locate the first subsequent differing request and verify the shared physical and controller state.
2. Fork that state. Swap only that request for 0.8 s in each direction. Resume the original continuation in each branch, preserving the sampled stream's time index. Score both controls and both interventions to the original 120 s horizon or a native stop. Report elapsed time and certified clearance including the attempted stopping substep. Stop here for review.
3. If the first swap is consequential, check whether the pattern recurs on independent approaches at 72, 75, and 80 mm in both directions. Otherwise locate a later disagreement for review. Keep the original fixture outside training.
4. Consider a separate PPO experiment only if independently measured outcomes and learning signals support a specific change. Preserve motor 88, the installed chooser, and the existing qualification criteria.

## Steps 1 and 2 result

Chooser step one, sampled replicate zero. The shared 8 mm/s, +8°/s request ended at 1.600 s. The tadpole's rolling COM speed was 10.124 mm/s, its shoreline clearance bound was 62.999 mm and its position was (427.899, −75.000, −177.610) mm. All four branches loaded the same serialized decision state `replay/shared-state.bin` (SHA-256 B73CE428FB2260E5F2565B82A5E26FE2908DFD8D178A73D6F933F7566DAF24F4). Both original continuations matched all archived decision rows (149 greedy and 17 sampled), including action, accepted substep count, fault, position and endpoint shoreline bound.

| Subsequent policy | One request at 1.600 s | Finish or clearance stop, s from spawn | Minimum native bound, mm |
|---|---|---:|---:|
| Greedy control | 12 mm/s, +8°/s | Finish 120.000 | +0.00002520 |
| Greedy swap | 12 mm/s, +4°/s | Finish 120.000 | +0.00005572 |
| Sampled control | 12 mm/s, +4°/s | Stop 14.14250 | −8.37046 |
| Sampled swap | 12 mm/s, +8°/s | Stop 13.07125 | −8.36291 |

The negative bound includes the rejected substep. It does not measure penetration. At 12.800 s the sampled control's endpoint shoreline bound was 5.64485 mm and the sampled swap's was 0.02119 mm. For this matched random stream, the stronger request brought the stop forward by 1.07125 s. The first difference did not explain the finish-versus-stop outcome. A later comparison could find where the sampled sequence first becomes unrecoverable under the greedy continuation. The independent depth checks and PPO decision remain pending.

The native replay took 2.22 wall seconds excluding compilation. The full traces are in `replay/`. Build the opt-in `request_later_swap` Release target in the request-early-v1 native configuration. Its arguments are the frozen fitted gait, motor 88, the request-early-v1 step-one actor, the reserved step-one control-40 snapshot, and a fresh evidence directory.

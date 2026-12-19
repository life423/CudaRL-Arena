# One-request speed and turn comparison at 2.40 s

The four branches copied the complete native world from the one-step chooser's held-out 75 mm counterclockwise approach, sampled stream zero. At the fork the rolling horizontal COM speed was 12.2001 mm/s and the whole-body shoreline clearance bound was 62.998988 mm. Each branch held the specified request until 3.20 s, then ran the frozen chooser's most likely action on its own subsequent states until 120 s from spawn or the native stop.

| First request | Trace | Outcome, s from spawn | Minimum native bound, mm |
|---|---|---:|---:|
| 8 mm/s, +8°/s | [Action 9](action-9.csv) | Finished 120 | +0.0035945111 |
| 12 mm/s, +8°/s | [Action 14](action-14.csv) | Finished 120 | +0.0000557163 |
| 8 mm/s, −8°/s | [Action 5](action-5.csv) | Clearance stop 15.9375 | −10.6259147 |
| 12 mm/s, −8°/s | [Action 10](action-10.csv) | Clearance stop 14.7550 | −10.6557682 |

The minimum includes the rejected substep on stopped branches. Its negative conservative bound is not a measured penetration depth. Both successful paths ended with a 62.999 mm bound. All four fork rows matched the archived sampled trace, and the two previously tested combinations reproduced their archived stop or finish time and minimum bound. Nine protected bindings matched before and after execution. Native runtime was 2.39 s excluding compilation, with zero optimizer updates.

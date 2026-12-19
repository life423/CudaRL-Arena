# Offline post-contact recovery check

This standalone C++17 program reads one complete 50 ms trajectory from the
runtime-v4 qualification CSV schema. It links no simulator or optimizer. Build
from the worktree root.

    cmake -S tools/pond-recovery-check -B build/pond-recovery-check
    cmake --build build/pond-recovery-check --config Release

Run the program from the output directory. With a multi-config generator the
binary is under Release.

    pond_recovery_check --self-test
    pond_recovery_check <path-to-pw30/run-v4/controls.csv> outward_swim 0 product

The command returns 0 for a pass, 2 for a non-passing outcome and 1 for missing
or malformed input. Controls must start at 1 and be consecutive in a single
trajectory. The scorer assumes a fixed request, a fresh world with zero
initial cumulative contact ledgers, and a certified whole-body minimum bed
gap for each control. A threshold-only, missing, or historical uncertified
clearance is unsuitable for this scorer.

## Proposed recovery criteria

These are recovery-only thresholds. Existing swim, turn, and rest gates are
independent.

- Start a 12-second clock at the first control with positive contact potential
  or a change in cumulative spring work or damping. A later contact never
  restarts the clock. The archive detects contact at control resolution.
- Report separation when a contact-free control has a positive minimum gap.
  Confirm lift-off after 0.5 continuous seconds without contact and with
  at least 1 mm minimum whole-body bed clearance. Confirm upright recovery
  after 1 continuous second of that clearance with body tilt at most 10°.
- A recovered trajectory ends the 12 seconds with 4 continuous seconds of
  clearance at least 1 mm, tilt at most 10°, depth error at most 1 mm and
  average horizontal COM progress along the fixed request at least 6 mm/s.
  Check actual displacement along the request over the entire window.
  Clearances refer to the minimum across the control's accepted substeps.
- Continue to require native acceptance, including the submerged envelope and
  0.5 mm overlap limit, throughout. A rejected or incomplete trajectory
  cannot pass. Also report the first trailing four-second mean projection
  below 6 mm/s once that transport threshold has previously been met.

## Archived comparison

The ordinary Godot runtime-v3 trace at `build/pw29/stall/run-01/controls.csv`
has the reported 50.50 s last spring-work event and 60 s endpoint of
0.568 mm/s horizontal COM speed and 117.300° tilt. Its reported bed clearance
is 5.968–5.978 mm. Its sloped clearance arithmetic was later corrected.
The separate runtime-v4 case 0 first contacts at 47.00 s and loses the
6 mm/s four-second projected progress threshold at 49.65 s. Last contact
activity is 51.65 s and lift-off is confirmed at 52.90 s. Upright recovery
and sustained swimming never qualify. At 60 s the last-control minimum gap is
8.782 mm, horizontal COM speed is 0.353 mm/s, and tilt is 124.910°.
See the [runtime-v3 trace report](../../docs/GODOT_SWIM_STALL_2026-11-23.md)
and [runtime-v4 qualification](../../docs/SHORELINE_RUNTIME_V4_RESULTS_2026-11-23.md).

## Held-out physical test proposal

Freeze six genuine submerged-bank contact starts before choosing or tuning a
controller. Use opposite slopes and a mix of front-first, tail-first and
oblique approaches. Retain the full native pre-contact snapshot, including
pose, velocity, servo targets and rates, request state, and accumulated
contact telemetry. Use calm water and one fixed 8 mm/s request with a
predeclared inward or tangential exit and feasible unchanged depth. Choose
fixtures where the request permits a clear four-second exit corridor. Keep
the request and body state continuous through impact. Keep the
always-outward archive as a separate challenge with conflicting intent.

Require all six trajectories to pass the criteria above and report each
separation, posture and transport time. In a physical test, capture all 5 ms
samples and apply the posture and depth ceilings to those samples during the
acceptance window. Retain the fixed turning, swim and rest scorecards as-is.

Compare the exact frozen 336 continuation on each matched start. A successful
continuation in the unchanged native body using only the four normal joint
outputs would witness actuator sufficiency for those starts. Capture applied
torques, joint tracking and work, contact loss and spring energy, and COM
motion after contact ends. Require the sustained window to be contact-free
so passive release alone cannot satisfy it. A failed finite search or a
failed 336 continuation does not establish insufficient actuator authority.
A zero angle target still drives the servo.

The evaluator and synthetic checks allocate no physical or optimizer work.
A future physical protocol needs its own authorization and evidence.

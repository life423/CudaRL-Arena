# Offline repeated turns

This standalone C++17 evaluator scores held heading requests in one continuous
trace. It uses recorded whole-body center of mass (COM) telemetry. The existing
[16 independent turn cases](../pond-candidate-check/check.cpp) and their
assessment rules stay separate.

```powershell
cmake -S tools/pond-repeated-turn-check -B build/pond-repeated-turn-check
cmake --build build/pond-repeated-turn-check --config Release
ctest --test-dir build/pond-repeated-turn-check -C Release --output-on-failure
& .\build\pond-repeated-turn-check\Release\pond_repeated_turn_check.exe schedule.csv trace.csv
```

The CLI writes JSON to stdout. Its exit status is 0 for a passing sequence, 1
for a scored failure and 2 for invalid input or arguments.
To export the test fixtures for inspection, run
`pond_repeated_turn_tests.exe --write-fixtures <new-directory>`.

## Input

Provide two unquoted numeric CSVs with these headers.

```text
start_tick,end_tick,from_course_deg,turn_deg
tick,body_generation,requested_course_deg,com_x_m,com_z_m,com_vx_m_s,com_vz_m_s,depth_m,tilt_deg,min_clearance_m,clearance_certified,physics_ok
```

- The schedule is fixed before scoring. Include at least 20 warmup ticks, a
  contiguous turn sequence with each request held at least 20 ticks, and both
  signs of 60° and 90°. Signs alternate. Each turn starts from the prior
  **requested** course. Compute the new course by adding the signed angle.
- Tick 0 records the initial state. Tick `n` records the end of control `n`
  at `n × 0.05 s`, with the actual request used for that control. A turn
  from `start_tick` to `end_tick` uses rows `start_tick + 1` through
  `end_tick`. Keep ticks contiguous even in a failed trace prefix. Record
  `body_generation` as a nonnegative counter that changes on every reset or
  body replacement, even when the capture clock continues. Use 0/1 for flags.
- Positions and velocities are mass-weighted whole-body COM in native world
  axes and SI units. Head/root position and yaw are outside the scoring inputs.
  Course is `atan2(-vz, vx)` in degrees, where positive turns are left.
  Depth is actual COM depth below the surface and tilt is degrees from upright.
- Supply each control's minimum certified lower clearance bound over the
  whole body and all its native substeps. Tick 0 supplies the initial bound.
  Record `clearance_certified=0` if a bound is unavailable. Mark a runtime
  stop with `physics_ok=0` where the trace contains the failed control. A
  head-only gap or an estimate from the drawn shoreline is insufficient.

## Score

- **Entry and response.** The last second before every request must have mean
  COM course within 5° of the starting request and projected speed at least
  6 mm/s. Response time is measured from request issuance to the first
  observable, direction-correct 10° change from that measured entry course.
  The response sample requires horizontal COM speed of at least 6 mm/s.
  Angle unwrapping uses samples moving at least 1 mm/s and distinguishes a
  short turn from circling the wrong way while the course is observable.
- **Settling.** In the final uninterrupted tracking streak, every sample
  must be within 5° of the intended directed change with at least 6 mm/s
  projected on the new heading. The streak must last at least 1 s and extend
  through the scheduled end. Settle time is measured to confirmation of the
  first second of that streak. The final second's mean COM velocity supplies
  the reported projection and course error even for a complete failed turn.
- **Radius and posture.** The effective radius divides horizontal COM path
  length by absolute unwrapped course change in radians, from the response
  sample to the start of the final tracking streak. It is unavailable without
  measurable turning motion in that interval. Record min/max sampled depth,
  max absolute depth drift from the initial COM depth, max sampled tilt and
  the minimum supplied certified clearance. Depth drift above 1 mm or tilt
  above 10° fails the turn. Clearance must remain strictly positive.
- **Failure and continuity.** A behavioral failure earns zero for that turn.
  Later turns can still be diagnosed on the same trace. A reset, runtime stop,
  loss of positive certified clearance, mismatched request or missing tail
  fails the affected turn and blocks all later turns. A reset sample is
  excluded from the old run's metrics. Prior passes stay visible, while every
  scheduled turn stays in the denominator. The sequence passes only when
  every turn passes. Missing diagnostic measurements are JSON `null`.

The scorer works at 50 ms resolution and trusts the producer's recorded
generation IDs and clearance certificates. Legacy isolated cases cannot be
stitched into a continuous result. A synthetic pass verifies the scoring
arithmetic. A behavioral claim requires a real uninterrupted trace with the
declared schedule and native telemetry.

# Flexible-tail Godot extension

From the repository root, build and stage the native extension for the
`flexible-tail-preview` project. Close its running pond window before staging.

```powershell
cmake -S tools/pond-flexible-tail-live -B build/flexible-tail/live-native -A x64
cmake --build build/flexible-tail/live-native --config Release --target stage_flexible_tail_live
```

The build uses matching Godot 4.4 C++ bindings and their prebuilt Windows x64
Release library. A linked worktree can use the original checkout's `external`
directory. Configure `CUDARL_GODOT_CPP_ROOT` and `CUDARL_GODOT_CPP_LIBRARY` for
another dependency location.

The stage target copies the built DLL into the project's extension directory.
Godot Project Manager can then run **Tadpole Pond | Flexible Tail**. The pond
starts live swimming automatically. The left column offers pause, speed,
continuous zoom, **Full pond**, **Latest replay** and **Details** with Restart.
The viewer preserves the live world during replay. **Back to live** returns to it.
The default native path uses the qualified15-action appended-feedback chooser16 and
frozen motor88 in live_data. The deployment manifest selects its separately
named file; previous coverage80 and chooser88 are preserved. The35-input native
consumer zero-pads old32-input models while preserving their observer mode.
All32 local fields remain; the new three inputs provide distant visitation
feedback. Motor actions are held80ms and chooser decisions0.8s,
matching the evaluator independently of rendering. The viewer performs saved
policy inference and physical simulation; PPO is a separate native GPU process.
The earlier manual motor remains archived. The deployment manifest
records model and library hashes separately from the recording files.
The four half-hour recordings contain native poses at 80 ms intervals.
The offline `tools/pond-flexible-tail-chooser/capture-watch.ps1` exporter
requires the exact source run and matching traces before staging recordings.

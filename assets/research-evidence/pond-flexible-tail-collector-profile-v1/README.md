# Frozen CUDA collector replay, December 15

The opt-in request collector replayed the prior one-step actor at temperature 0.5 on 1,024 worlds for 24 decisions. [Input and binary hashes](runs.json) and [paired results](frozen-comparison.json) identify the workload. Motor 88 was frozen. The profiling entry point returned before optimization.

| Elapsed seconds | Baseline | Batched clearance and forecasts | Final with pruning |
|---|---:|---:|---:|
| Full collection including final bootstrap | 177.236 | 59.902 | 38.214 |
| 24 waves only | 173.827 | 58.354 | 37.461 |
| GPU start and warm-up | 8.663 | 8.517 | 5.850 |
| GPU movement including prefetch | 112.927 | 14.393 | 13.978 |
| GPU observations | 51.596 | 34.805 | 17.437 |
| GPU timeout observations | 0.632 | 0.630 | 0.187 |

One timed collection per configuration. The end-to-end collector rate rose from 138.7 to 643.1 decisions/s (4.64×). This excludes compilation, process initialization, output export and optimization. The 10× objective is still open. See the individual [baseline](baseline.csv), [intermediate](combined.csv) and [final](proof-run.csv) waves. Host residuals include synchronization and accounting. They do not isolate transfer time.

The first wave's separate [instrumentation](queries.csv) recorded 1,303,268 patch visits during movement. Two worlds accounted for 570,815. Other clearance queries, including predicted poses and start placement, took 8,074,947 visits. Six substep proofs exhausted their work budget. The original stop behavior remains. Moving the search into separate device functions slowed the first five waves and was abandoned before a full run. The [prefetch-only check](cache-run.csv) covered one wave.

The collector computes tentative poses on private copies and certifies difficult queries concurrently. Only the original integration can produce accepted steps. It uses a cached proof only for the exact head and spine coordinates, falling back to the native query. The 20 mm prefetch hint changes work scheduling only. The final run included 2,741,120 extra scratch substeps. The authoritative runs all attempted 15,939,228 and accepted 15,939,010. None of the previews went into PPO. Forecast columns are evaluated independently. A section's lower bound only increases during refinement, so sections already above the current minimum cannot lower it. Once the running minimum falls below the broad bound the final maximum is fixed.

The full trace of inputs, logits, actions, old log probabilities, rewards, values, terminal flags and bootstrap inputs matched byte for byte, as did the final world, episode, counter and optimizer payload. This test covers the saved workload. It is not a general proof of all possible swims.

## Reproduction

From the minimal-foundation root use the sequence study's Release flags. Keep fresh directories for each replay. The saved training entry point and original inputs are pinned by [the previous run](../pond-flexible-tail-sequence-ppo-v1/data/bindings.json). The three pre-edit files with local changes are preserved as individual gzip archives in `source-before`.

```powershell
$b = 'build/flexible-tail/collector-speed-v1'
$src = 'tools/pond-flexible-tail-chooser'
$flags = 'RELIABLE_CHOOSER','COVERAGE_CHOOSER','DISTANT_COVERAGE','APPENDED_COVERAGE','REGION_CREDIT','THREE_DEPTHS','OPEN_WATER','MOVING_STARTS','MANEUVER_ROOM','DUAL_FORECAST','SHORE_PRACTICE','EPISODIC_BANK','REQUEST_SELECTION' | ForEach-Object { "-DCUDARL_$_=ON" }
$frozen = (Get-Content 'assets/research-evidence/pond-flexible-tail-sequence-ppo-v1/data/bindings.json' -Raw | ConvertFrom-Json).args
foreach ($variant in 'serial','parallel') {
    $dir = "$b/repro-$variant"
    $fast = if ($variant -eq 'parallel') { 'ON' } else { 'OFF' }
    cmake -S $src -B $dir -G 'Visual Studio 17 2022' -DCMAKE_CUDA_ARCHITECTURES=120 @flags "-DCUDARL_PREFETCH_CLEARANCE=$fast" "-DCUDARL_PARALLEL_FORECAST=$fast"
    if ($LASTEXITCODE) { throw 'Configure failed' }
    cmake --build $dir --config Release --target request_rollout_profile --parallel 6
    if ($LASTEXITCODE) { throw 'Build failed' }
    $frozen[5] = "$dir/run"
    $frozen[8] = '24'
    & "$dir/Release/request_rollout_profile.exe" @frozen
    if ($LASTEXITCODE) { throw 'Collector failed' }
}
node tools/pond-flexible-tail-qualification/collector-profile.mjs "$b/repro-serial/run" "$b/repro-parallel/run"
```

The launch argument paths in the archived bindings refer to the original workstation. The separate [paired screen](paired-frozen.json), [action analysis](action-audit.json) and [CPU reward replay](shadow.json) were read-only. The subsequent [approach-credit pilot](../pond-flexible-tail-approach-credit-v1/README.md) is separate.

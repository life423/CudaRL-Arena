param([string]$Output='assets/research-evidence/pond-flexible-tail-mirror-inference-v1/data')
$ErrorActionPreference='Stop'
$repo=(Resolve-Path "$PSScriptRoot/../..").Path
Set-Location -LiteralPath $repo
$root=[IO.Path]::GetFullPath($Output)
if(Test-Path -LiteralPath $root){throw "Output already exists; refusing to overwrite: $root"}
$exe=(Resolve-Path 'build/flexible-tail/mirror-inference-v1/native/Release/mirror_inference_capture.exe').Path
$gait=(Resolve-Path 'flexible-tail-preview/live_data/fitted-gait.bin').Path
$motor=(Resolve-Path 'flexible-tail-preview/live_data/exploration-motor-88.bin').Path
$chooser=(Resolve-Path 'flexible-tail-preview/live_data/exploration-chooser-appended-16.bin').Path
$fixtures=@{
    72=(Resolve-Path 'assets/research-evidence/pond-flexible-tail-three-depth-exploration-v1/qualification/fixtures/shore-72.bin').Path
    75=(Resolve-Path 'assets/research-evidence/pond-flexible-tail-three-depth-exploration-v1/qualification/fixtures/shore-75.bin').Path
    80=(Resolve-Path 'flexible-tail-preview/live_data/straight-evaluation-starts.bin').Path
}
$sourceFiles=@($exe,$gait,$motor,$chooser,(Join-Path $PSScriptRoot 'mirror-capture.cpp'),
    (Join-Path $PSScriptRoot '../pond-flexible-tail-chooser/rate-evaluate.cpp'),
    (Join-Path $PSScriptRoot '../pond-mirror-check/mirror.h'),
    (Join-Path $PSScriptRoot 'CMakeLists.txt')) + @($fixtures.Values)
$bindings=@($sourceFiles|ForEach-Object{
    $resolved=(Resolve-Path -LiteralPath $_).Path
    [pscustomobject]@{path=$resolved;sha256=(Get-FileHash -LiteralPath $resolved -Algorithm SHA256).Hash;bytes=(Get-Item -LiteralPath $resolved).Length}
})
$null=New-Item -ItemType Directory -Path $root
$bindings|ConvertTo-Json -Depth 4|Set-Content -LiteralPath "$root/bindings.json" -Encoding utf8
$runReceipts=@()
foreach($depth in 72,75,80){
    $caseOut=Join-Path $root "depth-$depth"
    $argsList=@($gait,$motor,$chooser,$fixtures[$depth],$caseOut,'0','--mirror-capture')
    $stdout=Join-Path $root "depth-$depth.stdout.log"
    $stderr=Join-Path $root "depth-$depth.stderr.log"
    $timer=[Diagnostics.Stopwatch]::StartNew()
    $proc=Start-Process -FilePath $exe -WindowStyle Hidden -ArgumentList $argsList -PassThru `
        -RedirectStandardOutput $stdout -RedirectStandardError $stderr
    $timeout=-not $proc.WaitForExit(90000)
    if($timeout){$proc.Kill();$proc.WaitForExit()}
    $timer.Stop()
    if($timeout){throw "Depth $depth exceeded the 90-second process limit."}
    if($proc.ExitCode -ne 0){throw "Depth $depth capture failed: $(Get-Content -LiteralPath $stderr -Raw)"}
    $m=Get-Content -LiteralPath (Join-Path $caseOut 'manifest.json') -Raw|ConvertFrom-Json
    $cases=@(Import-Csv (Join-Path $caseOut 'episodes.csv'))
    if($m.optimizer_updates -ne 0 -or $m.resets -ne 0 -or $m.episodes -ne 8 -or $cases.Count -ne 8 -or
        $m.attempted_substeps -gt 768000 -or @($cases|Where-Object {[int]$_.optimizer_updates -ne 0}).Count){
        throw "Depth $depth violated the preregistered inference-only limits."
    }
    $runReceipts+= [pscustomobject]@{depth_mm=$depth;exit_code=$proc.ExitCode;timeout=$false;wall_s=$timer.Elapsed.TotalSeconds;episodes=$cases.Count;attempted_substeps=$m.attempted_substeps;accepted_substeps=$m.accepted_substeps;optimizer_updates=$m.optimizer_updates}
}
foreach($binding in $bindings){if((Get-FileHash -LiteralPath $binding.path -Algorithm SHA256).Hash -ne $binding.sha256){throw "Frozen input changed during capture: $($binding.path)"}}
$totalAttempted=($runReceipts|Measure-Object attempted_substeps -Sum).Sum
$totalAccepted=($runReceipts|Measure-Object accepted_substeps -Sum).Sum
if($totalAttempted -gt 2304000){throw 'Total mirrored capture exceeded its 2,304,000-substep cap.'}
[pscustomobject]@{
    schema=1;mode='installed-chooser-mirrored-inference';created_utc=[DateTime]::UtcNow.ToString('o')
    chooser='appended-coverage-v3/update-16';motor='rate-response-v1/update-88';selection='deterministic argmax';sampling_seed=$null
    fixture_pairs=12;episodes=24;episode_horizon_s=120;stop_conditions=@('120-second horizon','first native fault')
    mirrored_axis='z reflection; same oval habitat and physical equations';
    attempted_substeps=$totalAttempted;accepted_substeps=$totalAccepted;maximum_substeps=2304000
    optimizer_updates=0;resets=0;depth_runs=$runReceipts;input_hashes='bindings.json'
}|ConvertTo-Json -Depth 6|Set-Content -LiteralPath (Join-Path $root 'manifest.json') -Encoding utf8
Write-Output "Capture complete: $root"

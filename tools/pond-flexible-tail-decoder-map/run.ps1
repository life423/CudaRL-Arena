# Native CPU replay only. Launch from PowerShell 7 after enabling CUDARL_DECODER_STALL_MAP.
param([switch]$DecoderStallMapV1)
$ErrorActionPreference = 'Stop'
if (!$DecoderStallMapV1) { throw 'Explicit -DecoderStallMapV1 opt-in required' }
Push-Location (Resolve-Path "$PSScriptRoot/../..")
try {
    $out='assets/research-evidence/pond-flexible-tail-decoder-stall-map-v1'
    $tool='tools/pond-flexible-tail-decoder-map'
    $exe='build/flexible-tail/decoder-stall-map-v1/native/Release/decoder_map.exe'
    $pins=[ordered]@{
        'build/flexible-tail/yaw-beat-v1/capture/eval-turn-worlds.bin'='4902A5050A09101D8E7115EE43DDF99F3288B99EF539A525548A5D3FC727BF1E'
        'flexible-tail-preview/live_data/fitted-gait.bin'='2192D3A710EE3DE4D4BC24E32891EB6AF9D09D1F81600215927AA38A59D716C6'
        'flexible-tail-preview/live_data/exploration-motor-88.bin'='01B74A18E83933E41734A29E9B6FB9ABDB9951DC2AB306D4F0CF4505015C561E'
        'assets/research-evidence/pond-flexible-tail-motor-speed-error-v1/continuation/training/actor-13.bin'='D735A2B0E61C6341426DA6627B95DCA5358460EF5951B26DF1501E49257F6DEE'
        'assets/research-evidence/pond-flexible-tail-motor-split-v1/training/actor-32.bin'='28A72A553236C59E55ED8391BCB050B9A81E996913E3D1CA05B03AF7E34CB142'
        'build/flexible-tail/motor-split-v1/study/eval-32/controls.csv'='B448E11D809180DDFB821DF72718061A018C7DE59A83720D31253FC853D2354F'
        'flexible-tail-preview/habitat.json'='554E9E0976F22CD6B473EAAB84559C7B9887358C4B620CEF4592D5FFFEC0C7DF'
    }
    if (Test-Path -LiteralPath $out) {throw "Evidence already exists: $out"}
    $argvPaths=@($pins.Keys)[0..5]
    $bound=@($pins.Keys)+@($exe,"$tool/protocol.json","$tool/run.ps1","$tool/mirror_check.h","$tool/map.cpp",
        "$tool/CMakeLists.txt","tools/pond-flexible-tail-steering/evaluate.cpp",
        "src/rl/flexible_tail_steering_policy.h","src/rl/flexible_tail_fast_steering.h",
        "src/rl/flexible_tail_stroke_metrics.h","src/rl/flexible_tail_beat_course.h",
        "src/rl/flexible_tail_transition.h","src/physics/flexible_tail.h","src/environment/flexible_tail_clearance.h")
    function Get-StudyHashes {
        foreach($path in $bound) {
            [pscustomobject]@{path=$path;sha256=(Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash}
        }
    }
    $before=@(Get-StudyHashes)
    foreach($row in $before) {
        if ($pins.Contains($row.path) -and $pins[$row.path] -ne $row.sha256) {throw "Protected input mismatch: $($row.path)"}
    }
    $null=New-Item -Type Directory -Path $out
    Copy-Item -LiteralPath "$tool/protocol.json" -Destination "$out/protocol.json"
    $before | Export-Csv "$out/before.csv" -NoTypeInformation
    $timer=[Diagnostics.Stopwatch]::StartNew()
    $success=$false
    $records=[Collections.Generic.List[object]]::new()
    $cases=[Collections.Generic.List[object]]::new()
    try {
        foreach($stage in (@('twins')+@(0..11))) {
            $folder = if ($stage -eq 'twins') { 'twins' } else { 'batch-{0:d2}' -f $stage }
            $arguments=@('--decoder-stall-map-v1',"$stage")+$argvPaths+@("$out/$folder")
            $sw=[Diagnostics.Stopwatch]::StartNew()
            $process=Start-Process -FilePath $exe -ArgumentList $arguments -PassThru -WindowStyle Hidden -WorkingDirectory (Get-Location).Path -RedirectStandardError "$out/$folder.stderr" -RedirectStandardOutput "$out/$folder.stdout"
            $ok=$process.WaitForExit([Math]::Max(1,[int](20000-$sw.ElapsedMilliseconds)))
            if (!$ok) {$process.Kill();$process.WaitForExit()}
            $elapsed=$sw.Elapsed.TotalSeconds
            $records.Add([pscustomobject]@{stage=$folder;exit_code=$process.ExitCode;seconds=$elapsed;timeout=(!$ok -or $elapsed -gt 20)})
            $records | Export-Csv "$out/stages.csv" -NoTypeInformation
            if (!$ok -or $elapsed -gt 20 -or $process.ExitCode -ne 0) {
                throw "Study stopped at $folder. $(Get-Content "$out/$folder.stderr" -Raw)"
            }
            if ($stage -eq 'twins') {
                $twins=@(Import-Csv "$out/twins/twins.csv")
                $starts=@(Import-Csv "$out/twins/starts.csv")
                if($twins.Count -ne 8 -or $starts.Count -ne 96 -or
                   @($twins | Where-Object { $_.pass -ne '1' -or $_.accepted_source -ne '4800' -or $_.accepted_twin -ne '4800' }).Count -ne 0) {throw 'Physics twin check failed'}
                (Get-FileHash "$out/twins/twins.csv").Hash | Set-Content "$out/twins/qualified"
            } else {
                $batch=@(Import-Csv "$out/$folder/cases.csv")
                if($batch.Count -ne 88 -or @($batch | Where-Object { $_.fault -ne '0' -or $_.accepted -ne '4800' -or $_.attempted -ne '4800' }).Count -ne 0) {throw 'Invalid trial'}
                foreach ($trial in $batch) {$cases.Add($trial)}
            }
            Write-Output ("{0} complete in {1:N3}s. {2} trials." -f $folder,$elapsed,$cases.Count)
        }
        if ($cases.Count -ne 1056 -or (Compare-Object (0..1055) @($cases|ForEach-Object {[int]$_.id}))) { throw 'Trial key mismatch' }
        $cases | Sort-Object {[int]$_.id} | Export-Csv "$out/cases.csv" -NoTypeInformation
        $success=$true
    } finally {
        $after=@(Get-StudyHashes)
        $after | Export-Csv "$out/after.csv" -NoTypeInformation
        $intact=!(Compare-Object $after $before -Property path,sha256)
        [ordered]@{study='decoder-stall-map-v1'; utc=[DateTime]::UtcNow.ToString('o'); backend='C++ CPU';
            diagnostic_input_substitution=$true; completed=($success -and $intact); unchanged_hashes=$intact;
            wall_seconds=$timer.Elapsed.TotalSeconds; completed_batches_trials=$cases.Count; ppo_updates=0; optimizer_steps=0
        } | ConvertTo-Json | Set-Content "$out/receipt.json"
        if (!$intact) {throw 'Study files changed'}
    }
} finally { Pop-Location }

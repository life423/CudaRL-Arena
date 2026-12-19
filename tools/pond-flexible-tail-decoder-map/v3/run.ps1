# PowerShell 7. Only the CPU decoder_map_v3 build can be used here.
param([switch]$DecoderStallMapV3)
$ErrorActionPreference='Stop'
if (!$DecoderStallMapV3){throw 'Explicit -DecoderStallMapV3 required'}
Push-Location (Resolve-Path "$PSScriptRoot/../../..")
try {
    $dir='tools/pond-flexible-tail-decoder-map/v3'
    $build='build/flexible-tail/decoder-stall-map-v3/native'
    $out='assets/research-evidence/pond-flexible-tail-decoder-stall-map-v3'
    if (Test-Path -LiteralPath $out){throw 'This version is already reserved. No retry or overwrite.'}
    $exe="$build/harness/Release/decoder_map_v3.exe"
    $pins=[ordered]@{
        "$dir/protocol.json"='7DAAD1F953BCE37B5BEE40603F938FC5AA946DB1A4B4336DC5DC59D59BA46F5E'
        "$dir/../report.ps1"='58E2C746C92FD9448599EF3BF21C8F25FD2879190BB717125FDEDA39C58A7A85'
    }
    $ref=(Get-Content -Raw "$dir/protocol.json"|ConvertFrom-Json).reference
    $base=$ref.study
    $pins["$base/cases.csv"]=$ref.sha256_cases
    $pins["$base/analysis/manifest.csv"]=$ref.sha256_manifest
    $pins["$base/protocol.json"]=$ref.sha256_protocol
    foreach($item in 'before','after'){$pins["$base/$item.csv"]=$ref.sha256_before_after}
    function Assert-Matches($map) {
        foreach ($item in $map.GetEnumerator()){
            if ((Get-FileHash -LiteralPath $item.Key -Algorithm SHA256).Hash -ne $item.Value){throw "Changed input: $($item.Key)"}
        }
    }
    Assert-Matches $pins
    $previous=Import-Csv "$base/before.csv"
    $paths=@($previous.path)[0..5]
    foreach($entry in $previous){$pins[$entry.path]=$entry.sha256}
    foreach($entry in (Import-Csv "$base/analysis/manifest.csv")){$pins["$base/$($entry.file)"]=$entry.sha256}
    foreach($file in $exe,"$dir/CMakeLists.txt","$dir/run.ps1","$dir/compare.ps1","$dir/oscillator.cpp","$build/v1_scoring.h"){
        $pins[$file]=(Get-FileHash $file).Hash
    }
    function Get-StudySnapshot {
        foreach($file in $pins.Keys){[pscustomobject]@{path=$file;sha256=(Get-FileHash -LiteralPath $file).Hash}}
    }
    $before=@(Get-StudySnapshot)
    foreach ($row in $before){if($row.sha256 -ne $pins[$row.path]){throw "Unexpected input $($row.path)"}}
    $null=New-Item -Type Directory -Path $out
    Copy-Item "$dir/protocol.json" "$out/protocol.json"
    $before | Export-Csv "$out/before.csv" -NoTypeInformation
    $success=$false
    $gains=@("0","0.5","2")
    $results=[Collections.Generic.List[object]]::new()
    $stages=[Collections.Generic.List[object]]::new()
    function Invoke-FrozenBatch([string]$gain,[string]$index,[string]$folder){
        $arguments=@('--decoder-stall-map-v3',$index)+$paths+@($folder,$gain)
        $sw=[Diagnostics.Stopwatch]::StartNew()
        $p=Start-Process -FilePath $exe -WorkingDirectory (Get-Location).Path -ArgumentList $arguments -PassThru -WindowStyle Hidden -RedirectStandardOutput "$folder.stdout" -RedirectStandardError "$folder.stderr"
        $ended=$p.WaitForExit([Math]::Max(1,[int](20000-$sw.ElapsedMilliseconds)))
        if (!$ended){$p.Kill();$p.WaitForExit()}
        $seconds=$sw.Elapsed.TotalSeconds
        $stages.Add([pscustomobject]@{k=$gain;stage=$index;seconds=$seconds;exit_code=$p.ExitCode;timeout=(!$ended -or $seconds -gt 20)})
        $stages | Export-Csv "$out/stages.csv" -NoTypeInformation
        if (!$ended -or $seconds -gt 20 -or $p.ExitCode -ne 0){throw "Stopped in $folder. $(Get-Content "$folder.stderr" -Raw)"}
        if($index -eq 'twins'){return}
        $rows=@(Import-Csv "$folder/cases.csv")
        if($rows.Count -ne 88){throw 'Batch not accounted for'}
        foreach($row in $rows){
            if($row.attempted -ne $row.accepted -or
                !(($row.fault -eq '0' -and $row.accepted -eq '4800') -or
                ($row.fault -eq '7' -and [int]$row.accepted -lt 4800 -and [int]$row.accepted%64 -eq 0))){
                throw "Native gate failed on trial $($row.id)"
            }
        }
        return $rows
    }
    $clock=[Diagnostics.Stopwatch]::StartNew()
    try {
        Invoke-FrozenBatch '0' 'twins' "$out/twins"
        foreach($file in 'twins','starts'){
            if ((Get-FileHash "$out/twins/$file.csv").Hash -ne (Get-FileHash "$base/twins/$file.csv").Hash){throw "Preflight $file changed"}
        }
        $pairs=@(Import-Csv "$out/twins/twins.csv")
        if($pairs.Count -ne 8 -or @($pairs|Where-Object { $_.pass -ne '1' -or [double]$_.max_scaled_error -ne 0 -or [double]$_.max_com_error_m -ne 0 }).Count){throw 'Exact mirror gate failed'}
        (Get-FileHash "$out/twins/twins.csv").Hash | Set-Content "$out/twins/qualified"
        Write-Output 'Eight exact direct-target twins verified.'
        foreach($gain in $gains){
            $dest="$out/k-$gain"
            $null=New-Item -ItemType Directory -Path $dest
            $rows=@(foreach($i in 0..11){
                Invoke-FrozenBatch $gain "$i" ("$dest/batch-{0:d2}" -f $i)
            })
            if($rows.Count -ne 1056 -or (Compare-Object (0..1055) @($rows|ForEach-Object {[int]$_.id}))){throw 'Wrong trial set'}
            $rows | Sort-Object {[int]$_.id} | Export-Csv "$dest/cases.csv" -NoTypeInformation
            & "$dir/compare.ps1" -Evidence $dest -Baseline $base
            $v=Get-Content -Raw "$dest/verdict.json" | ConvertFrom-Json
            $groups=@(Import-Csv "$dest/levels.csv" | Where-Object {$_.mode -eq 'native' -and $_.arm -eq 'aligned' -and [int]$_.completed -gt 0} | Group-Object motor,side)
            $sweep=($v.aligned_collapses -eq 0 -and $v.zero_collapses -eq 0 -and $v.course_losses -gt 0 -and $groups.Count -eq 6)
            $results.Add([pscustomobject]@{
                k=$gain;total=$rows.Count;target_rejected=@($rows|Where-Object fault -eq 7).Count
                map_accepted=($rows|Measure-Object accepted -Sum).Sum;native_aligned_completed=$v.aligned_completed
                native_aligned_collapses=$v.aligned_collapses;course_losses=$v.course_losses;native_zero_completed=$v.zero_completed
                native_zero_collapses=$v.zero_collapses;zero_speed_violations=$v.zero_speed_violations
                native_pass=$v.native_pass;asymmetry_trigger=$sweep
            })
            $results | Export-Csv "$out/summary.csv" -NoTypeInformation
            Write-Output ("k=$gain measured. "+($results[-1]|ConvertTo-Json -Compress))
        }
        foreach($result in $results){
            if(!$result.asymmetry_trigger){continue}
            $gain=$result.k
            $dest="$out/k-$gain"
            (Get-FileHash "$dest/verdict.json").Hash | Set-Content "$dest/sweep-approved"
            $sweep=@(Invoke-FrozenBatch $gain 'asym' "$dest/asym")
            if($sweep.Count -ne 88 -or (Compare-Object (0..87) @($sweep|ForEach-Object {[int]$_.id}))){throw 'Incomplete asymmetry data'}
            # In this supplemental arm the v1 dose fields index the fixed asymmetry, NOT bias.
            $neutral=@{}
            foreach($row in $sweep){
                if($row.trim_step -eq '0'){$neutral[$row.phase+'-'+$row.reflected]=$row}
            }
            $scored=foreach($row in $sweep){
                $refRow=$neutral[$row.phase+'-'+$row.reflected]
                $s=-[Math]::Sign([int]$row.trim_step)
                if($refRow.fault -ne '0' -or $row.fault -ne '0'){throw 'Stopped fixed command'}
                [pscustomobject]@{
                    k=$gain;id=$row.id;phase=$row.phase;reflected=$row.reflected;bias=0;asym=[int]$row.trim_step/20
                    late_deg=$row.late_course_change_deg;late_delta_toward_deg=$s*([double]$row.late_course_change_deg-[double]$refRow.late_course_change_deg)
                    all_deg=$row.all_course_change_deg;all_delta_toward_deg=$s*([double]$row.all_course_change_deg-[double]$refRow.all_course_change_deg)
                    late_speed=$row.late_speed_mm_s;late_speed_delta=[double]$row.late_speed_mm_s-[double]$refRow.late_speed_mm_s
                    late_swing=$row.late_score_rad;late_swing_delta=[double]$row.late_score_rad-[double]$refRow.late_score_rad
                    class=$row.class;late_above_0p6=$row.late_above_0p6
                }
            }
            $scored|Sort-Object {[int]$_.id}|Export-Csv "$dest/asym/comparison.csv" -NoTypeInformation
            Write-Output "k=$gain conditional sweep complete."
        }
        $success=$true
    }finally{
        $elapsed=$clock.Elapsed.TotalSeconds
        $after=@(Get-StudySnapshot)
        $after | Export-Csv "$out/after.csv" -NoTypeInformation
        $ok=!(Compare-Object $before $after -Property path,sha256)
        [ordered]@{study='decoder-stall-map-v3';backend='C++ CPU';utc=[DateTime]::UtcNow.ToString('o')
            diagnostic_input_substitution=$true;completed=($success -and $ok);unchanged_hashes=$ok
            wall_seconds=$elapsed;process_seconds=($stages|Measure-Object seconds -Sum).Sum
            gains_scored=$results.Count;ppo_updates=0;optimizer_steps=0
            accepted=($success -and $ok -and @($results | Where-Object native_pass -eq $true).Count -gt 0)
        } | ConvertTo-Json | Set-Content "$out/receipt.json"
        if(!$ok){throw 'Study inputs changed'}
    }
} finally {Pop-Location}

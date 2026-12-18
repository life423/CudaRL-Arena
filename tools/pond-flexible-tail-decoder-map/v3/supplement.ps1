param([switch]$FixedAsymmetryV3)
$ErrorActionPreference='Stop'
if(!$FixedAsymmetryV3){throw 'Opt-in fixed command sweep only'}
Push-Location (Resolve-Path "$PSScriptRoot/../../..")
try {
    $dir='tools/pond-flexible-tail-decoder-map/v3'
    $primary='assets/research-evidence/pond-flexible-tail-decoder-stall-map-v3'
    $out="$primary/fixed-asymmetry-supplement"
    $exe='build/flexible-tail/decoder-stall-map-v3/native/harness/Release/decoder_map_v3.exe'
    if(Test-Path $out){throw 'No retries'}
    $receipt=Get-Content -Raw "$primary/receipt.json"|ConvertFrom-Json
    if(!$receipt.completed -or !$receipt.unchanged_hashes -or $receipt.accepted){throw 'Unexpected primary result'}
    if((Get-FileHash "$primary/after.csv").Hash -ne (Get-FileHash "$primary/before.csv").Hash){throw 'Changed archive'}
    $pins=Import-Csv "$primary/after.csv"
    $ref=(Get-Content "$primary/protocol.json" -Raw | ConvertFrom-Json).reference
    if ((Get-FileHash "$($ref.study)/before.csv").Hash -ne $ref.sha256_before_after){throw 'Unexpected input manifest'}
    $paths=@((Import-Csv "$($ref.study)/before.csv").path)[0..5]
    $results=@(Import-Csv "$primary/summary.csv")
    $files=@($pins.path)+@("$dir/supplement.ps1","$dir/supplement.json","$primary/twins/twins.csv","$primary/summary.csv")
    foreach($result in $results){$files+="$primary/k-$($result.k)/pairs.csv"}
    function Get-StudySnapshot{
        foreach ($path in $files){[pscustomobject]@{path=$path;sha256=(Get-FileHash $path).Hash}}
    }
    $before=@(Get-StudySnapshot)
    if(Compare-Object $pins $before[0..($pins.Count-1)] -Property path,sha256){throw 'Unverified inputs'}
    $twins=Import-Csv "$primary/twins/twins.csv"
    if($twins.Count -ne 8 -or @($twins|Where-Object { $_.pass -ne '1' -or [double]$_.max_scaled_error -ne 0 -or [double]$_.max_com_error_m -ne 0}).Count -or
        (Get-FileHash "$primary/twins/twins.csv").Hash -ne (Get-Content "$primary/twins/qualified")){throw 'Invalid twin check'}
    $null=New-Item -Type Directory -Path "$out/twins"
    Copy-Item "$primary/twins/qualified" "$out/twins/qualified"
    Copy-Item "$dir/supplement.json" "$out/protocol.json"
    $before | Export-Csv "$out/before.csv" -NoTypeInformation
    $stages=[Collections.Generic.List[object]]::new()
    $success=$false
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
        foreach($result in $results){
            $gain=$result.k
            if ($gain -notin '0','0.5','2' -or $result.asymmetry_trigger -ne 'False' -or (Test-Path "$primary/k-$gain/asym")){throw 'Wrong gain or duplicate sweep'}
            $cases=Import-Csv "$primary/k-$gain/pairs.csv" | Where-Object { $_.motor -eq 'split32' -and $_.mode -eq 'native' -and $_.arm -in 'aligned','zero' }
            $loss=@($cases|Where-Object { $_.arm -eq 'aligned' -and $_.course_loss -eq 'True'}).Count
            if ($cases.Count -ne 96 -or @($cases | Where-Object arm -eq 'aligned').Count -ne 80 -or
                @($cases | Where-Object {$_.completed -ne 'True' -or $_.collapsed -ne 'False'}).Count -or !$loss){continue}
            $dest="$out/k-$gain"
            $null=New-Item -Type Directory -Path $dest
            [ordered]@{basis='complete native split32';rows=96;collapses=0;course_losses=$loss;input=(Get-FileHash "$primary/k-$gain/pairs.csv").Hash} | ConvertTo-Json | Set-Content "$dest/sweep-approved"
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
        [ordered]@{study='fixed-asymmetry-supplement';backend='C++ CPU';utc=[DateTime]::UtcNow.ToString('o')
            diagnostic_input_substitution=$true;completed=($success -and $ok);unchanged_hashes=$ok
            wall_seconds=$elapsed;process_seconds=($stages|Measure-Object seconds -Sum).Sum
            gains_scored=$stages.Count;fixed_trials=($stages.Count*88);ppo_updates=0;optimizer_steps=0
            used_for_qualification=$false
        } | ConvertTo-Json | Set-Content "$out/receipt.json"
        if(!$ok){throw 'Study inputs changed'}
    }
} finally {Pop-Location}

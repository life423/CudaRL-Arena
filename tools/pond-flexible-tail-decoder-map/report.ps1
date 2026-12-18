# Read completed native results only. No executable or model is loaded.
param([string]$Evidence="$PSScriptRoot/../../assets/research-evidence/pond-flexible-tail-decoder-stall-map-v1")
$ErrorActionPreference='Stop'
[Threading.Thread]::CurrentThread.CurrentCulture=[Globalization.CultureInfo]::InvariantCulture
$root=(Resolve-Path -LiteralPath $Evidence).Path
$destination="$root/analysis"
if(Test-Path -LiteralPath $destination){throw "Refusing to overwrite existing report"}
$receipt=Get-Content "$root/receipt.json" -Raw | ConvertFrom-Json
if(!$receipt.completed -or !$receipt.unchanged_hashes -or $receipt.optimizer_steps -or $receipt.ppo_updates){throw 'Invalid receipt'}
if ((Get-FileHash "$root/before.csv").Hash -ne (Get-FileHash "$root/after.csv").Hash){throw 'Changing inputs'}
$cases=@(Import-Csv "$root/cases.csv")
if($cases.Count -ne 1056){throw 'Missing trials'}
function Get-Median([double[]]$numbers){
    if ($numbers.Length -eq 0){return 0.0}
    [Array]::Sort($numbers)
    $lo=($numbers.Length-1) -shr 1
    return ($numbers[$lo]+$numbers[$numbers.Length -shr 1])/2.0
}
function Get-Mean($rows, $column) {
    [double]$sum=0
    foreach ($row in $rows){$sum+=[double]$row.$column}
    return $sum/$rows.Count
}
$manifest=[Collections.Generic.List[object]]::new()
$decisions=0
$cycles=0
$near=0
$stepMax=0.0
for($batch=0;$batch -lt 12;$batch++){
    $sub='batch-{0:d2}' -f $batch
    $turns=Import-Csv "$root/$sub/decisions.csv" | Group-Object id -AsHashTable -AsString
    $beats=Import-Csv "$root/$sub/cycles.csv" | Where-Object detector -eq minima | Group-Object id -AsHashTable -AsString
    if ($turns.Count -ne 88){throw 'Bad decision groups'}
    foreach($file in 'decisions.csv','cycles.csv','cases.csv'){
        $manifest.Add([pscustomobject]@{file="$sub/$file";sha256=(Get-FileHash "$root/$sub/$file").Hash})
    }
    foreach ($i in ($batch*88)..($batch*88+87)) {
        $t=$cases[$i];$id=[string]$i
        if ($t.id -ne $id -or $t.fault -ne 0 -or $t.accepted -ne 4800 -or $t.attempted -ne 4800 -or
            [double]$t.clearance_mm -le 0 -or [double]$t.tilt_deg -gt 10 -or [double]$t.depth_error_mm -gt 1){throw "Invalid body state $i"}
        $log=$turns[$id]
        if ($log.Count -ne 75 -or [double]$log[0].raw_radius -le .08 -or [double]$log[0].decoder_radius -le .08 -or [double]$log[0].feedback_speed_mm_s -le 6){throw "Decision count or start mismatch $i"}
        $prior=0.0; $d=0; $hits=0
        foreach($rec in $log){
            $amp=[Math]::Pow(2,[Math]::Tanh([double]$rec.used_amp_logit))
            $factor=[Math]::Pow(1.5,[Math]::Tanh([double]$rec.used_phase_logit))
            $delta=[Math]::Abs([double]$rec.applied_trim-$prior)
            $stepMax=[Math]::Max($stepMax,$delta)
            if ([int]$rec.decision -ne $d -or [Math]::Abs([double]$rec.time_s-$d*.08) -gt 1e-6 -or
                [Math]::Abs([double]$rec.amplitude_factor-$amp) -gt 1e-6 -or [Math]::Abs([double]$rec.frequency_factor-$factor) -gt 1e-6 -or
                [Math]::Abs([double]$rec.requested_trim-[double]$t.trim) -gt 1e-6 -or $delta -gt .020001 -or
                [double]$rec.pitch_target -ne 0 -or [int]$rec.decoder_near -ne [int]([double]$rec.decoder_radius -lt .08)){throw "Factor, time or trim mismatch $id/$d"}
            $prior=[double]$rec.applied_trim
            $d++;$hits+=[int]$rec.decoder_near
        }
        if($hits -ne [int]$t.decoder_near_decisions){throw "Near-rest mismatch $id"}
        $near+=$hits; $decisions+=$d
        $events=@($beats[$id] | Where-Object {$_})
        $cycles+=$events.Count
        foreach($prefix in 'all','late'){
            $inWindow=if($prefix -eq 'all'){$events}else{$events|Where-Object late -eq 1}
            $swings=[double[]]@($inWindow | ForEach-Object {if($_){[double]$_.swing_rad}})
            $big=@($swings|Where-Object {$_ -gt .6}).Count
            $med=Get-Median $swings
            if ($swings.Count -ne [int]$t."$($prefix)_cycles" -or $big -ne [int]$t."$($prefix)_above_0p6" -or
                [Math]::Abs($med-[double]$t."$($prefix)_score_rad") -gt 1e-8){throw "Stroke mismatch $id"}
        }
        $label=if($med -lt .30){'collapsed'}elseif($med -gt .60 -and [double]$t.late_min_root_rad -lt 0 -and [double]$t.late_max_root_rad -gt 0){'full'}else{'biased'}
        if($label -ne $t.class){throw "Label mismatch $id"}
    }
}
$levels=[Collections.Generic.List[object]]::new()
$limits=[Collections.Generic.List[object]]::new()
function Get-Collapse($points) {
    $index=-1
    $above=@()
    foreach($point in $points){
        if($index -lt 0 -and [double]$point.late_score_rad -lt .3){$index=[Math]::Abs([int]$point.trim_step)}
        elseif($index -ge 0 -and [double]$point.late_score_rad -ge .3){$above+=([Math]::Abs([int]$point.trim_step)*.05)}
    }
    $threshold=if ($index -lt 0){'>0.25'}else{'{0:0.00}' -f ($index*.05)}
    [pscustomobject]@{step=$index;threshold=$threshold;recoveries=($above -join '|')}
}
foreach ($g in ($cases|Group-Object motor,mode,side)){
    $meta=$g.Group[0]
    $sideSign=if($meta.side -eq 'left'){-1}else{1}
    foreach ($direction in 'aligned','opposed'){
        $sign=if($direction -eq 'aligned'){$sideSign}else{-$sideSign}
        $pool=@()
        $eligible=@{}
        foreach($mag in 0..5){
            $step=$sign*$mag
            $rows=@($g.Group|Where-Object {[int]$_.trim_step -eq $step})
            if($rows.Count -ne 8){throw 'Bad sweep size'}
            $new=0
            foreach ($item in $rows) {
                $key=$item.phase+'-'+$item.reflected
                if (!$mag){$eligible[$key]=$item.class -ne 'collapsed'}
                if ($eligible[$key] -and $item.class -eq 'collapsed'){$new++}
            }
            $point=[pscustomobject]@{
                motor=$meta.motor;mode=$meta.mode;side=$meta.side;direction=$direction;trim_step=$step;trim=$step*.05
                starts=$rows.Count;late_score_rad=Get-Median $rows.late_score_rad
                full=@($rows|Where-Object class -eq full).Count;biased=@($rows|Where-Object class -eq biased).Count
                collapsed=@($rows|Where-Object class -eq collapsed).Count;newly_collapsed=$new
                near_rest=@($rows|Where-Object near_rest -eq 1).Count
                decoder_near=@($rows|Where-Object {[int]$_.decoder_near_decisions -gt 0}).Count
                mean_root_rad=Get-Mean $rows 'late_mean_root_rad';side_share=Get-Mean $rows 'late_turn_side_share'
                speed_mm_s=Get-Mean $rows 'late_speed_mm_s';projected_mm_s=Get-Mean $rows 'late_projected_mm_s'
                course_deg=Get-Mean $rows 'late_course_change_deg';cycles=Get-Mean $rows 'late_cycles'
                above_0p6=Get-Mean $rows 'late_above_0p6'
            }
            $pool+=$point
            # Each zero-trim trial serves as a paired reference only once per side.
            if($mag -or $direction -eq 'aligned'){$levels.Add($point)}
        }
        for($index=-1;$index -lt 8;$index++){
            $selected=if($index -eq -1){$pool}else{
                $g.Group | Where-Object {([int]$_.phase*2+[int]$_.reflected) -eq $index -and ([int]$_.trim_step*$sign) -ge 0} | Sort-Object {[Math]::Abs([int]$_.trim_step)}
            }
            if(@($selected).Count -ne 6){throw 'Missing trim level'}
            $first=Get-Collapse $selected
            $limits.Add([pscustomobject]@{motor=$meta.motor;mode=$meta.mode;side=$meta.side;direction=$direction;
                phase=$(if($index -lt 0){'pooled'}else{$index -shr 1});reflected=$(if($index -ge 0){$index%2})
                threshold=$first.threshold;step=$first.step;recovery_at=$first.recoveries})
        }
    }
}
if (($levels|Measure-Object starts -Sum).Sum -ne 1056){throw 'Double-counted references'}
$verdicts=foreach($motor in 'motor88','parent29','split32'){
    $base=@($limits | Where-Object {$_.motor -eq $motor -and $_.phase -eq 'pooled' -and $_.direction -eq 'aligned'})
    $s=@{}
    foreach ($l in $base){$s[$l.mode+'_'+$l.side]=$l.step}
    $x=$s.native_left; $y=$s.native_right
    $separated=($x -gt 0 -and $y -gt 0 -and [Math]::Abs($x-$y) -gt 1) -or
        ($x -lt 0 -and $y -in 1..4) -or ($y -lt 0 -and $x -in 1..4)
    $known=$s.even_left -gt 0 -and $s.even_right -gt 0
    $match=$known -and [Math]::Abs($s.even_left-$s.even_right) -le 1
    $repro=@($levels|Where-Object {$_.motor -eq $motor -and $_.direction -eq 'aligned' -and $_.mode -eq 'native' -and $_.newly_collapsed -ge 6}).Count -gt 0
    $fix=$separated -and $match
    [pscustomobject]@{motor=$motor;native_trim_sensitive=$repro;native_gap_over_one_step=$separated
        both_projected_thresholds_measured=$known;fixes_threshold_gap=$fix;neither=(!$repro -and !$fix)}
}
$summary=[ordered]@{
    trajectories=$cases.Count; decisions=$decisions; minima_cycles=$cycles;above_0p6=($cases|Measure-Object all_above_0p6 -Sum).Sum
    max_observed_slew=$stepMax; safety_stops=0; near_rest_trials=@($cases|Where-Object near_rest -eq 1).Count
    decoder_near_trials=@($cases|Where-Object {[int]$_.decoder_near_decisions -gt 0}).Count
    decoder_near_decisions=$near;full=@($cases|Where-Object class -eq full).Count
    biased=@($cases|Where-Object class -eq biased).Count; collapsed=@($cases|Where-Object class -eq collapsed).Count
    map_accepted=($cases|Measure-Object accepted -Sum).Sum; verdicts=$verdicts
    low_cycles=@($cases|Where-Object {[int]$_.late_cycles -lt 2}).Count
    note='Diagnostic labels measure stroke swing only. No autonomous turns were scored. Threshold comparisons use aligned trim. A threshold beyond 0.25 was never observed.'
}
$null=New-Item -ItemType Directory -Path $destination
$levels | Export-Csv "$destination/levels.csv" -NoTypeInformation
$limits | Export-Csv "$destination/thresholds.csv" -NoTypeInformation
$manifest | Export-Csv "$destination/manifest.csv" -NoTypeInformation
$cases | Where-Object near_rest -eq 1 | Export-Csv "$destination/near-rest.csv" -NoTypeInformation
$summary | ConvertTo-Json -Depth 4 | Set-Content "$destination/summary.json"
$summary | ConvertTo-Json -Depth 4

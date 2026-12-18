# Offline scoring. No simulation or checkpoint load.
param([string]$Evidence="$PSScriptRoot/../../../assets/research-evidence/pond-flexible-tail-decoder-stall-map-v2")
$ErrorActionPreference='Stop'
[Threading.Thread]::CurrentThread.CurrentCulture=[Globalization.CultureInfo]::InvariantCulture
$root=(Resolve-Path $Evidence).Path
$dest="$root/comparison"
if(Test-Path $dest){throw 'Comparison already exists'}
$spec=Get-Content "$root/protocol.json" -Raw|ConvertFrom-Json
$base=(Resolve-Path "$PSScriptRoot/../../../$($spec.reference.study)").Path
if((Get-FileHash "$base/cases.csv").Hash -ne $spec.reference.sha256_cases){throw 'Wrong baseline'}
foreach($p in $root,$base){
    $r=Get-Content "$p/receipt.json" -Raw|ConvertFrom-Json
    $metrics=Get-Content "$p/analysis/summary.json" -Raw|ConvertFrom-Json
    if(!$r.completed -or !$r.unchanged_hashes -or $r.optimizer_steps -or $r.ppo_updates -or
       $metrics.trajectories -ne 1056 -or $metrics.decisions -ne 79200 -or $metrics.safety_stops){throw 'Unverified inputs'}
}
$v1=@(Import-Csv "$base/cases.csv")
$v2=@(Import-Csv "$root/cases.csv")
if($v1.Count -ne 1056 -or $v2.Count -ne 1056){throw 'Trial count mismatch'}
function Get-Value($x) {
    if([string]::IsNullOrWhiteSpace($x) -or ![double]::IsFinite([double]$x)){throw 'Missing metric'}
    return [double]$x
}
function Get-SwingError($prior,$after){
    if($prior -eq 0){if($after -eq 0){return 0.0}; return [double]::PositiveInfinity}
    return [Math]::Abs($after-$prior)/$prior
}
$pairs=foreach($id in 0..1055){
    $a=$v1[$id]; $b=$v2[$id]
    if([int]$a.id -ne $id){throw "Invalid trial $id"}
    foreach($key in 'id','motor','mode','phase','reflected','side','trim_step','trim','attempted','accepted','fault'){
        if ($a.$key -ne $b.$key){throw "Trial $id key mismatch $key"}
    }
    $side=if($a.side -eq 'left'){1}else{-1}
    $sign=if([int]$a.trim_step -ne 0){-[Math]::Sign([int]$a.trim_step)}else{$side}
    $subset=if([int]$a.trim_step -eq 0){'zero'}elseif($side -eq $sign){'aligned'}else{'opposed'}
    $x=$sign*(Get-Value $a.late_course_change_deg); $y=$sign*(Get-Value $b.late_course_change_deg)
    $u=$sign*(Get-Value $a.all_course_change_deg); $v=$sign*(Get-Value $b.all_course_change_deg)
    $change=Get-SwingError (Get-Value $a.late_score_rad) (Get-Value $b.late_score_rad)
    $whole=Get-SwingError (Get-Value $a.all_score_rad) (Get-Value $b.all_score_rad)
    [pscustomobject]@{
        id=$id;motor=$a.motor;mode=$a.mode;side=$a.side;phase=$a.phase;reflected=$a.reflected;subset=$subset;trim_step=[int]$a.trim_step
        old_class=$a.class;new_class=$b.class;old_swing_rad=$a.late_score_rad;new_swing_rad=$b.late_score_rad
        zero_max_error_pct=$(if ($subset -eq 'zero'){100*[Math]::Max($change,$whole)})
        zero_fail=($subset -eq 'zero' -and [Math]::Max($change,$whole) -gt .05)
        old_late_deg=$x;new_late_deg=$y;late_delta_deg=($y-$x);old_all_deg=$u;new_all_deg=$v;all_delta_deg=($v-$u)
        course_loss=($y -lt $x -or $v -lt $u); magnitude_loss=([Math]::Abs($y) -lt [Math]::Abs($x) -or [Math]::Abs($v) -lt [Math]::Abs($u))
        old_speed_mm_s=$a.late_speed_mm_s;new_speed_mm_s=$b.late_speed_mm_s;new_near_rest=$b.near_rest
    }
}
function Get-Average($items,$key){
    [double]$sum=0
    foreach($row in $items){$sum+=[double]$row.$key}
    return $sum/$items.Count
}
$levels=foreach($g in ($pairs|Group-Object motor,mode,side,trim_step)){
    $q=$g.Group
    if($q.Count -ne 8){throw 'Incorrect matched group size'}
    [pscustomobject]@{
        motor=$q[0].motor;mode=$q[0].mode;side=$q[0].side;subset=$q[0].subset;trim=([int]$q[0].trim_step/20)
        old_collapsed=@($q|Where-Object old_class -eq collapsed).Count;new_collapsed=@($q|Where-Object new_class -eq collapsed).Count
        old_late_deg=Get-Average $q old_late_deg;new_late_deg=Get-Average $q new_late_deg;late_delta_deg=Get-Average $q late_delta_deg
        old_all_deg=Get-Average $q old_all_deg;new_all_deg=Get-Average $q new_all_deg;all_delta_deg=Get-Average $q all_delta_deg
        old_speed=Get-Average $q old_speed_mm_s;new_speed=Get-Average $q new_speed_mm_s
        late_losses=@($q|Where-Object late_delta_deg -lt 0).Count;full_window_losses=@($q|Where-Object all_delta_deg -lt 0).Count
        either_losses=@($q|Where-Object course_loss -eq $true).Count
    }
}
$stats=foreach($g in ($pairs|Group-Object subset)){
    $q=$g.Group
    $cells=@($levels|Where-Object subset -eq $g.Name)
    [pscustomobject]@{
        subset=$g.Name;n=$q.Count;old_collapsed=@($q|Where-Object old_class -eq collapsed).Count
        new_collapsed=@($q|Where-Object new_class -eq collapsed).Count;course_loss=@($q|Where-Object course_loss -eq $true).Count
        loss_2_6=@($q|Where-Object late_delta_deg -lt 0).Count;loss_0_6=@($q|Where-Object all_delta_deg -lt 0).Count
        magnitude_loss=@($q|Where-Object magnitude_loss -eq $true).Count;groups=$cells.Count
        groups_loss_2_6=@($cells|Where-Object late_delta_deg -lt 0).Count
        groups_loss_0_6=@($cells|Where-Object all_delta_deg -lt 0).Count
    }
}
$zero=@($pairs|Where-Object subset -eq zero)
$oldLines=Get-Content "$base/cases.csv"
$newLines=Get-Content "$root/cases.csv"
$exactZero=@($zero | Where-Object { $oldLines[1+$_.id] -ceq $newLines[1+$_.id] }).Count
$collapse=@($pairs|Where-Object new_class -eq collapsed).Count
$swing=@($zero|Where-Object zero_fail -eq $true).Count
$loss=@($pairs|Where-Object course_loss -eq $true).Count
if($zero.Count -ne 96 -or $levels.Count -ne 132){throw 'Missing group'}
$verdict=[ordered]@{
    passed=($collapse -eq 0 -and $swing -eq 0 -and $loss -eq 0);trials=$pairs.Count
    collapsed=$collapse;zero_swing_violations=$swing;zero_rows_exact=$exactZero
    max_zero_error_pct=($zero|Measure-Object zero_max_error_pct -Maximum).Maximum
    course_regressions=$loss;breakdown=$stats
    course_units='Degrees toward held trim (zero uses requested side). The aligned series is primary. Opposed trials are stress controls.'
}
$null=New-Item -Type Directory -Path $dest
$pairs|Export-Csv "$dest/pairs.csv" -NoTypeInformation
$levels|Export-Csv "$dest/levels.csv" -NoTypeInformation
$verdict|ConvertTo-Json -Depth 5|Set-Content "$dest/verdict.json"
$verdict|ConvertTo-Json -Depth 5

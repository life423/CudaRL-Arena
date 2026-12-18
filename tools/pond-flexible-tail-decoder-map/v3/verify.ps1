# Post-run CSV audit only. No physics, actor inference or optimizer.
param([string]$Root="$PSScriptRoot/../../../assets/research-evidence/pond-flexible-tail-decoder-stall-map-v3")
$ErrorActionPreference='Stop'
[Threading.Thread]::CurrentThread.CurrentCulture=[Globalization.CultureInfo]::InvariantCulture
$out=(Resolve-Path $Root).Path
$extra="$out/fixed-asymmetry-supplement"
if(Test-Path "$out/verification"){throw 'Existing verification'}
foreach ($archive in $out,$extra){
    $status=Get-Content -Raw "$archive/receipt.json"|ConvertFrom-Json
    if(!$status.completed -or !$status.unchanged_hashes -or $status.ppo_updates -or $status.optimizer_steps -or
        (Get-FileHash "$archive/after.csv").Hash -ne (Get-FileHash "$archive/before.csv").Hash){throw 'Incomplete or changed receipt'}
}
$weights=[IO.File]::ReadAllBytes((Resolve-Path "$PSScriptRoot/../../../flexible-tail-preview/live_data/fitted-gait.bin"))
$ca=[BitConverter]::ToSingle($weights,44+4*2109)
$cb=[BitConverter]::ToSingle($weights,44+4*2110)
$blocked=[Collections.Generic.List[object]]::new()
$verification=foreach($gain in "0","0.5","2"){
    $cases=Import-Csv "$out/k-$gain/cases.csv"
    $paired=Import-Csv "$out/k-$gain/pairs.csv"
    $sweep=Import-Csv "$extra/k-$gain/asym/comparison.csv"
    $mirror=0.;$err=0.;$phaseErr=0.;$fixedError=0.
    $count=0;$accepted=0;$nRejected=0;$fixedCount=0;$full=0
    foreach($j in 0..12){
        $fixed=$j -eq 12
        $folder=if($fixed){"$extra/k-$gain/asym"}else{"$out/k-$gain/batch-{0:d2}" -f $j}
        $rows=@{}
        foreach($line in [IO.File]::ReadLines("$folder/decisions.csv")){
            if ($line.StartsWith('id,')){continue}
            $t=$line.Split(',')
            $key=100*[int]$t[0]+[int]$t[1]
            $rows.Add($key,$t)
        }
        $next=@{}
        $series=@{}
        $rejections=@{}
        foreach($line in [IO.File]::ReadLines("$folder/oscillator.csv")){
            if($line.StartsWith('id,')){continue}
            $r=$line.Split(',')
            $id=[int]$r[0];$ix=[int]$r[1]
            $key=100*$id+$ix
            $t=$rows[$key]
            if(!$t -or $ix -ne [int]$series[$id] -or $rejections[$id]){throw 'Nonconsecutive decisions'}
            $rows.Remove($key)
            $series[$id]=$ix+1
            $psi=[double]$r[3];$phi=[double]$r[4]
            $ang=[Math]::Atan2([double]$t[12],[double]$t[13]/(2*[Math]::PI))
            $phaseErr=[Math]::Max($phaseErr,[Math]::Abs($phi-$ang))
            $prev=if($ix){[double]$next[$id]}else{$phi}
            $phaseErr=[Math]::Max($phaseErr,[Math]::Abs($prev-$psi))
            $frequency=[double]$t[11]
            $rate=2*[math]::PI*$frequency+[double]$gain*[math]::Sin($phi-$psi)
            $phaseErr=[Math]::Max($phaseErr,[Math]::Abs($psi+.08*$rate-[double]$r[6]))
            $next[$id]=[double]$r[6]
            $a=[double]$t[10];$bias=[double]$r[8];$asym=[double]$r[9]
            $w=[math]::Tanh($ca*[math]::Tanh([math]::Tanh(.5*[math]::Sin($psi)))+$cb*[math]::Tanh([math]::Tanh(.5*[math]::Cos($psi))))
            $target=$bias+$a*$w+$asym*[math]::Abs($w)
            $err=[math]::Max($err,[math]::Abs($target-[double]$r[10]))
            $mirror=[math]::Max($mirror,[double]$r[11])
            $unsafe=[math]::Abs([double]$r[10]) -gt 1.
            if ([double]$r[2] -ne [double]$gain -or [int]$r[12] -ne [int](!$unsafe) -or [math]::Abs($bias-[double]$t[5]) -gt 1e-6){throw 'Mismatched command'}
            if($fixed){
                $fixedCount++
                if($a -ne 1 -or $frequency -ne 1 -or $bias -ne 0 -or $unsafe -or
                    [math]::Abs($asym-[double]$sweep[$id].asym) -gt 1e-6){throw 'Wrong fixed command'}
            }else{
                if($asym -ne 0){throw 'Active asymmetry in primary'}
                $count++
                if($unsafe){
                    $nRejected++;$rejections[$id]=$true
                    $p=$paired[$id]
                    if([int]$cases[$id].fault -ne 7 -or [int]$cases[$id].accepted -ne 64*$ix){throw 'Unaccounted command failure'}
                    $blocked.Add([pscustomobject]@{k=$gain;id=$id;arm=$p.arm;motor=$p.motor;mode=$p.mode;side=$p.side;trim=$p.trim
                        time_s=$t[2];amplitude=$a;wave=$w;bias=$bias;target=$target;outside_without_bias=([Math]::Abs($a*$w) -gt 1)})
                }else{$accepted++}
            }
        }
        if($rows.Count -ne 0 -or $series.Count -ne 88){throw 'Missing decisions'}
        foreach($id in $series.Keys){if(!$rejections[$id] -and $series[$id] -ne 75){throw 'Incomplete valid trajectory'}}
    }
    foreach($row in $sweep){
        $i=[int]$row.phase*22+(1-[int]$row.reflected)*11+5-[int][math]::Round(20*[double]$row.asym)
        $fixedError=[math]::Max($fixedError,[math]::Abs([double]$row.late_deg+[double]$sweep[$i].late_deg))
        if($row.class -eq 'full'){$full++}
    }
    if($mirror -gt 1e-6 -or $phaseErr -gt 1e-6 -or $err -gt 1e-6 -or
       $fixedCount -ne 6600 -or ($cases|Measure-Object accepted -Sum).Sum -ne 64*$accepted){throw 'Formula or accounting mismatch'}
    [pscustomobject]@{k=$gain;command_attempts=$count;accepted=$accepted;over_limit=$nRejected
        max_phase_error=$phaseErr;max_target_error_rad=$err;max_command_parity_error=$mirror
        fixed_commands=$fixedCount;fixed_full=$full;fixed_mirror_error_deg=$fixedError}
}
$null=New-Item -Type Directory "$out/verification"
$blocked|Export-Csv "$out/verification/rejected.csv" -NoTypeInformation
$verification|Export-Csv "$out/verification/checks.csv" -NoTypeInformation
$verification|ConvertTo-Json

param(
    [string]$Run='build/flexible-tail/shore-boundary-v1',
    [string]$Evidence='assets/research-evidence/pond-flexible-tail-shore-boundary-v1',
    [switch]$ManeuverRoom
)
$ErrorActionPreference='Stop'
Set-Location -LiteralPath (Split-Path -Parent (Split-Path -Parent $PSScriptRoot))
$runRoot=(Resolve-Path -LiteralPath $Run).Path
$evidenceRoot=(Resolve-Path -LiteralPath $Evidence).Path
$result=Get-Content "$runRoot/training/result.json" -Raw | ConvertFrom-Json
$receipt=Get-Content "$runRoot/training.receipt.json" -Raw | ConvertFrom-Json
$selection=Get-Content "$runRoot/selection/selected.json" -Raw | ConvertFrom-Json
if($result.stage -ne 'complete' -or $result.updates_completed -ne 128 -or
   $result.executed_samples -ne 1048576 -or $receipt.exit -ne 0 -or $receipt.timeout){
    throw 'A complete bounded PPO run and a successful process receipt are required.'
}
$selected=[int]$selection.update
$screenRejected=$ManeuverRoom -and $null -eq $selection.update -and $selection.reason
if(!$screenRejected -and ($selected -lt 8 -or $selected -gt 128 -or $selected % 8 -or
   (Get-FileHash "$runRoot/training/actor-$selected.bin").Hash -ne $selection.actor_sha256)){
    throw 'Selected checkpoint does not match its frozen identity.'
}
foreach($v in (Get-Content "$evidenceRoot/protected-inputs.json" -Raw | ConvertFrom-Json)){
    if((Get-FileHash -LiteralPath $v.path).Hash -ne $v.sha256){throw "Changed protected input $($v.path)"}
}
$ledger="$runRoot/ledger-build/Release/depth_ledger.exe"
$checkpointDir="$runRoot/training/checkpoints"
$ledgerMode=if($ManeuverRoom){'--maneuver-room'}else{'--shore-boundary'}
& $ledger $checkpointDir $ledgerMode "$runRoot/cohorts.csv" | Set-Content -Encoding ascii "$runRoot/depth-ledger.csv"
if($LASTEXITCODE){throw 'Native per-lane checkpoint audit failed.'}
$depths=@(Import-Csv "$runRoot/depth-ledger.csv")
$cohorts=@(Import-Csv "$runRoot/cohorts.csv")
function Total($rows,$key){return ($rows | Measure-Object -Property $key -Sum).Sum}
if($depths.Count -ne 3 -or $cohorts.Count -ne 15 -or
   (Total $cohorts 'starts') -ne $result.starts -or (Total $cohorts 'clearance_stops') -ne $result.clearance_stops -or
   (Total $cohorts 'time_limits') -ne $result.training_time_limits -or (Total $cohorts 'near_decisions') -ne $result.near_decisions -or
   (Total $cohorts 'minibatch_presentations') -ne 1024*$result.executed_actor_steps){
    throw 'Checkpoint lane counts and trainer totals differ.'
}
foreach($d in $depths){
    $native=@($result.depth_samples | Where-Object mm -eq $d.depth_mm)
    $groups=@($cohorts | Where-Object depth_mm -eq $d.depth_mm)
    if($native.Count -ne 1 -or [int]$d.unique_PPO_decisions -gt $native[0].transitions -or
       (Total $groups 'unique_PPO_decisions') -ne [int]$d.unique_PPO_decisions -or
       (Total $groups 'minibatch_presentations') -ne [int]$d.minibatch_presentations -or
       [int]$d.final_fields_changed_when_history_cleared -eq 0){
        throw "Unreconciled decisions or visitation feedback at $($d.depth_mm) mm."
    }
}
$expectedLanes=if($ManeuverRoom){@{interior=512;tangent=256}}else{@{interior=640;tangent=128}}
foreach($name in $expectedLanes.Keys){
    if((Total @($cohorts | Where-Object practice -eq $name) 'lanes') -ne $expectedLanes[$name]){
        throw "Invalid $name cohort"
    }
}
if((Total $cohorts 'lanes') -ne 1024){throw 'Wrong total number of training worlds.'}
if($ManeuverRoom){
    $events=@(Import-Csv "$runRoot/training/maneuver-rewards.csv")
    $actions=@(Import-Csv "$runRoot/sampled-actions.csv")
    if($events.Count -ne 384 -or $actions.Count -ne 225){throw 'Incomplete maneuver evidence.'}
    foreach($depth in $result.depth_samples){
        $rows=@($events | Where-Object depth_mm -eq $depth.mm)
        $sampled=@($actions | Where-Object depth_mm -eq $depth.mm)
        if($rows.Count -ne 128 -or ($rows.update | Sort-Object -Unique).Count -ne 128 -or
           (Total $rows 'decisions') -ne $depth.transitions -or
           ((Total $rows 'first_spawn')+(Total $rows 'later_spawn')) -ne $depth.transitions -or
           (Total $sampled 'sampled_decisions') -ne $depth.transitions){
            throw "Incomplete maneuver decisions at $($depth.mm) mm."
        }
        foreach($name in 'negative_rate','zero_rate','positive_rate'){
            $sgn=@{negative_rate=-1;zero_rate=0;positive_rate=1}[$name]
            $signed=@($sampled | Where-Object { [math]::Sign([int]$_.requested_deg_s) -eq $sgn })
            if((Total $rows $name) -ne (Total $signed 'sampled_decisions')){
                throw "Signed request counts disagree at $($depth.mm) mm."
            }
        }
    }
}

$target=Join-Path $evidenceRoot 'training'
if(Test-Path -LiteralPath $target){throw 'Training archive already exists.'}
$inspectionRoot=$runRoot
if($ManeuverRoom){
    $bindings=Get-Content "$runRoot/bindings.json" -Raw | ConvertFrom-Json
    $boundInspection=@($bindings | Where-Object { $_.path.Replace('\','/').EndsWith('/preflight/maneuver-inputs.json') })
    if($boundInspection.Count -ne 1 -or (Get-FileHash $boundInspection[0].path).Hash -ne $boundInspection[0].sha256){
        throw 'Missing or inconsistent training-bound maneuver preflight.'
    }
    $inspectionRoot=Split-Path -Parent (Split-Path -Parent (Resolve-Path $boundInspection[0].path))
}
$null=New-Item -ItemType Directory $target
$null=New-Item -ItemType Directory "$target/preflight"
foreach($name in 'bindings.json','training.receipt.json','depth-ledger.csv','cohorts.csv'){
    Copy-Item -LiteralPath "$runRoot/$name" -Destination $target
}
Copy-Item -LiteralPath "$inspectionRoot/preflight-bindings.json" -Destination $target
foreach($name in 'curriculum-preflight.json','moving-geometry.json','distant-parity.json','distant-senses.json','parent-import.json','time-limit-bootstrap-check.json'){
    Copy-Item -LiteralPath "$inspectionRoot/preflight/$name" -Destination "$target/preflight"
}
if($ManeuverRoom){
    Get-ChildItem -LiteralPath "$inspectionRoot/preflight" -File -Filter '*.json' | Copy-Item -Destination "$target/preflight" -Force
    Copy-Item -LiteralPath "$runRoot/sampled-actions.csv" -Destination $target
    Copy-Item -LiteralPath "$runRoot/training/maneuver-rewards.csv" -Destination $target
}
Copy-Item -LiteralPath "$inspectionRoot/inspect-process/inspection.receipt.json" -Destination "$target/preflight"
Copy-Item -LiteralPath "$runRoot/training/result.json" -Destination $target
Copy-Item -LiteralPath "$runRoot/training/updates.csv" -Destination $target
Copy-Item -LiteralPath "$runRoot/selection/selected.json" -Destination $target
$checkpoints=foreach($i in (0..128)){
    [pscustomobject]@{update=$i;actor_sha256=(Get-FileHash "$runRoot/training/actor-$i.bin").Hash
        session_sha256=(Get-FileHash "$checkpointDir/session-$i.bin").Hash}
}
$checkpoints | Export-Csv "$target/checkpoints.csv" -NoTypeInformation
$keep=if($screenRejected){@(128)}else{@($selected,128) | Select-Object -Unique}
foreach($i in $keep){
    Copy-Item -LiteralPath "$runRoot/training/actor-$i.bin" -Destination $target
    Copy-Item -LiteralPath "$checkpointDir/session-$i.bin" -Destination $target
    if((Get-FileHash "$target/actor-$i.bin").Hash -ne $checkpoints[$i].actor_sha256 -or
       (Get-FileHash "$target/session-$i.bin").Hash -ne $checkpoints[$i].session_sha256){
        throw "Archived checkpoint $i differs"
    }
}
Write-Output "Recorded 129 checkpoint identities, training exposure at three depths and sessions $($keep -join ', ')."

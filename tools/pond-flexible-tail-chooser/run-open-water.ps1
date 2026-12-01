param(
    [switch]$Train,
    [switch]$MovingStarts,
    [switch]$ShoreBoundary,
    [switch]$ManeuverRoom,
    [string]$ForecastReceipt,
    [string]$TangentReceipt,
    [string]$CloseTangentReceipt,
    [string]$Output,
    [string]$ReplayReceipt
)
$ErrorActionPreference='Stop'
$repository=Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location -LiteralPath $repository
if(([int]$ShoreBoundary.IsPresent+[int]$MovingStarts.IsPresent+[int]$ManeuverRoom.IsPresent) -gt 1){throw 'Choose one study'}
if (!$Output) {
    $Output=if($ManeuverRoom){'build/flexible-tail/maneuver-room-v1'}elseif($ShoreBoundary){'build/flexible-tail/shore-boundary-v1'}elseif($MovingStarts){'build/flexible-tail/moving-start-chooser-v1'}else{'build/flexible-tail/open-water-chooser-v1'}
}
$shared=Get-Content tools/pond-flexible-tail-steering/run-seven-stages.ps1 -Raw
$begin=$shared.IndexOf('$children=')
$end=[regex]::Match($shared,'(?m)^try\{').Index
. ([scriptblock]::Create($shared.Substring($begin,$end-$begin)))
$root=(Resolve-Path -LiteralPath $Output).Path
$native=(Resolve-Path "$root/trainer-build/Release/pond_flexible_tail_rate_chooser.exe").Path
$parentDir='assets/research-evidence/pond-flexible-tail-north-bank-three-depth-v1/training'
$parentUpdate=112
if($ShoreBoundary -or $ManeuverRoom){
    $parentDir='assets/research-evidence/pond-flexible-tail-three-depth-exploration-v1/data/training'
    $parentUpdate=128
}
$parent=(Resolve-Path "$parentDir/session-$parentUpdate.bin").Path
$parentActor=(Resolve-Path "$parentDir/actor-$parentUpdate.bin").Path
$parentTask=(Get-Content "$parentDir/result.json" -Raw|ConvertFrom-Json).task
$motor=(Resolve-Path 'flexible-tail-preview/live_data/exploration-motor-88.bin').Path
$gait=(Resolve-Path 'flexible-tail-preview/live_data/fitted-gait.bin').Path
$startsPath=if($ManeuverRoom){'assets/research-evidence/pond-flexible-tail-reliable-chooser-v1/data/inputs/train-worlds.bin'}else{'build/flexible-tail/yaw-beat-v1/capture/train-worlds.bin'}
$starts=(Resolve-Path -LiteralPath $startsPath).Path
$grandparent='build/flexible-tail/three-depth-exploration-v1/training/checkpoints/session-128.bin'
$grandparentActor='build/flexible-tail/three-depth-exploration-v1/training/actor-128.bin'
if($ManeuverRoom){
    $grandparent="$parentDir/session-128.bin"
    $grandparentActor="$parentDir/actor-128.bin"
}
$expected=@{
    $parent='6797224633C5E08F53C5937ECF1D1DF226805CCD9DBCBE2DB5A36AF0DFFA891E'
    $parentActor='F8B2E7D62E4BFA5412F166C70F7A89EE960ECAFE7FBE939D3083ED5DFFB4E10C'
    $motor='01B74A18E83933E41734A29E9B6FB9ABDB9951DC2AB306D4F0CF4505015C561E'
    $grandparent='6362831E113966B6B63A036B4219ED0DCFA89C0350988485504CC5C9AB87D8CC'
    $grandparentActor='7A16B85CDF19E98D150510F0D24713B592A2EB7DC5ADB124880B0E4EB30473A4'
}
if($MovingStarts){
    $previous='build/flexible-tail/open-water-chooser-v1/training'
    $expected["$previous/actor-104.bin"]='932CCF8E942C25A6901CB07B69E0B87243A3BA571FC559BEE94E189AA365FA93'
    $expected["$previous/checkpoints/session-104.bin"]='76BAA03292340D370444A24DE790925B0A56D0213F30D8A22DF37FE76FC32291'
}
if($ShoreBoundary -or $ManeuverRoom){
    $expected[$parent]=$expected[$grandparent]
    $expected[$parentActor]=$expected[$grandparentActor]
}
foreach($file in $expected.Keys){if((Get-FileHash -LiteralPath $file).Hash -ne $expected[$file]){throw "Wrong checkpoint: $file"}}
$files=@($gait,$motor,$starts,$parent,$parentActor,$native,$grandparent,$grandparentActor,"$parentDir/result.json",
    "$PSScriptRoot/train.cu","$PSScriptRoot/rate_session.cuh","$PSScriptRoot/bank_training_starts.h",
    $PSCommandPath,'src/rl/flexible_tail_three_depth_map.h','flexible-tail-preview/live_data/exploration-chooser-appended-16.bin',
    'flexible-tail-preview/habitat.json')
if($MovingStarts){
    $files+=@("$PSScriptRoot/moving_placement_audit.cuh","$PSScriptRoot/CMakeLists.txt",
             "$previous/actor-104.bin","$previous/checkpoints/session-104.bin")
}
if($ShoreBoundary){
    $studyPath='assets/research-evidence/pond-flexible-tail-shore-boundary-v1'
    $recoveries='assets/research-evidence/pond-flexible-tail-moving-start-recovery-v1/results/per-start.csv'
    $files+=@("$PSScriptRoot/moving_placement_audit.cuh","$PSScriptRoot/CMakeLists.txt","$studyPath/protocol.md",
             "$studyPath/selection-protocol.md",'src/rl/flexible_tail_rate_chooser.h','src/rl/flexible_tail_curved_bank.h',$recoveries)
}
if($ManeuverRoom){
    $studyPath='assets/research-evidence/pond-flexible-tail-maneuver-room-v1'
    $files+=@("$studyPath/protocol.md","$studyPath/turn-release-check.md","$studyPath/selection-protocol.md","$studyPath/final-gates.md","$studyPath/protected-inputs.json",
        'src/rl/flexible_tail_maneuver_room.h','src/rl/flexible_tail_rate_chooser.h',
        "$PSScriptRoot/moving_placement_audit.cuh","$PSScriptRoot/CMakeLists.txt")
    foreach($saved in (Get-Content "$studyPath/protected-inputs.json" -Raw|ConvertFrom-Json)){
        if((Get-FileHash -LiteralPath $saved.path).Hash -ne $saved.sha256){throw "Changed protected input: $($saved.path)"}
        $files+=@($saved.path)
    }
}
$inspectionRoot=$root
if($ManeuverRoom){
    $buildHash=(Get-FileHash -LiteralPath $native).Hash
    $inspectionRoot=Join-Path $root ("inspection-"+$buildHash.Substring(0,16))
    $null=New-Item -ItemType Directory -Path $inspectionRoot -Force
}
$proof="$inspectionRoot/preflight"
$script:bindings=@(Bind-Files $files)
try {
    if(!$Train){
        if(Test-Path "$inspectionRoot/preflight-bindings.json"){throw 'Inspection already attempted; preserve its evidence'}
        Json "$inspectionRoot/preflight-bindings.json" $bindings
        Wait-Native (Start-Native 'inspection' $native @('inspect-fork',$gait,$motor,$starts,$proof,'1','60','0',$parent,$parentTask,'35') "$inspectionRoot/inspect-process" 75)
    }else{
        if((Test-Path "$root/training") -or (Test-Path "$root/bindings.json")){throw 'Training already attempted'}
        $before=Get-Content "$inspectionRoot/preflight-bindings.json" -Raw|ConvertFrom-Json
        foreach($bound in $before){if((Get-FileHash -LiteralPath $bound.path).Hash -ne $bound.sha256){throw "Preflight input changed: $($bound.path)"}}
    }
    $inspectResult=Get-Content "$inspectionRoot/inspect-process/inspection.receipt.json" -Raw|ConvertFrom-Json
    if($inspectResult.exit -ne 0 -or $inspectResult.timeout -or $inspectResult.executable -ne $native){throw 'Invalid input inspection'}
    foreach($name in 'curriculum-preflight','parent-import','distant-senses','time-limit-bootstrap-check'){
        $check=Get-Content "$proof/$name.json" -Raw|ConvertFrom-Json
        if(!$check.pass){throw "Input check failed: $name"}
    }
    if($MovingStarts -or $ShoreBoundary -or $ManeuverRoom){
        $geometry=Get-Content "$proof/moving-geometry.json" -Raw|ConvertFrom-Json
        $placementCount=if($ShoreBoundary -or $ManeuverRoom){768}else{1536}
        if(!$geometry.pass -or $geometry.paired_placements -ne $placementCount -or $geometry.optimizer_updates -ne 0){throw 'Unverified stratified placement build'}
    }
    if($ManeuverRoom){
        $expansion=Get-Content "$proof/input-expansion.json" -Raw|ConvertFrom-Json
        $sensing=Get-Content "$proof/maneuver-inputs.json" -Raw|ConvertFrom-Json
        if(!$sensing.pass -or !$expansion.pass -or $expansion.worlds -ne 1024 -or $expansion.inputs_before -ne 35 -or
            $expansion.inputs_after -ne 50 -or $expansion.GPU_actor_difference -ne 0 -or $expansion.GPU_critic_difference -ne 0 -or
            !$expansion.new_actor_critic_weights_and_moments_zero -or $sensing.new_Adam_age -ne 0){throw 'Widening changed parent controls or learning state'}
    }
    $import=Get-Content "$proof/parent-import.json" -Raw|ConvertFrom-Json
    if(!$import.full_state_exact_before_counter_rebase -or $import.parent_update -ne $parentUpdate -or
        $import.optimizer_updates -ne 0 -or
        (!$ManeuverRoom -and (Get-FileHash -LiteralPath "$proof/parent-actor.bin").Hash -ne $expected[$parentActor])){throw 'Inexact parent import'}
    Assert-Frozen
    if(!$Train){return}
    if($ManeuverRoom){
        $forecast=Get-Content -LiteralPath $ForecastReceipt -Raw|ConvertFrom-Json
        if($forecast.pass -ne $true -or $forecast.pairs -ne 90 -or $forecast.actual_safe -le 0 -or $forecast.actual_stop -le 0 -or
            $forecast.recognized_safe -lt .75*$forecast.actual_safe -or $forecast.recognized_stop -lt .75*$forecast.actual_stop -or
            $forecast.safe_gap_mae_mm -gt 12){throw 'Held-out forecast classifications or clearance error failed'}
        $tangent=Get-Content -LiteralPath $TangentReceipt -Raw|ConvertFrom-Json
        if(!$tangent.pass -or $tangent.prefix_failures -ne 0 -or $tangent.actual_clear -le 0 -or $tangent.actual_stop -le 0){
            throw 'Curved-entry close-bank validation failed'
        }
        $close=Get-Content -LiteralPath $CloseTangentReceipt -Raw|ConvertFrom-Json
        if($close.prefix_failures -ne 0 -or $close.recognized_stop -lt $close.actual_stop -or $close.actual_stop -le 0){
            throw 'Known dangerous turn releases misclassified'
        }
        $files+=@($ForecastReceipt,$TangentReceipt,$CloseTangentReceipt,(Join-Path (Split-Path -Parent $CloseTangentReceipt) 'tangent.csv'),"$proof/input-expansion.json","$proof/maneuver-inputs.json",
                 "$proof/moving-geometry.json","$proof/moving-placements.csv","$proof/parent-actor.bin")
        $script:bindings=@(Bind-Files $files)
    }elseif($ShoreBoundary){
        $rewardProof="$studyPath/reward-audit/verification.json"
        if((Get-Content $rewardProof -Raw|ConvertFrom-Json).pass -ne $true){throw 'Reward preflight failed'}
        $recovered=@(Import-Csv $recoveries|Where-Object {$_.upstream_mm -eq '120' -and $_.greedy128 -eq '1'})
        if($recovered.Count -ne 12){throw 'Missing confirmed upstream recoveries with frozen motor 88'}
        $files+=@($rewardProof,"$proof/moving-geometry.json","$proof/moving-placements.csv")
        $script:bindings=@(Bind-Files $files)
    }else{
        if(!$ReplayReceipt){$ReplayReceipt="$root/replay-gate.json"}
        $gate=Get-Content -LiteralPath $ReplayReceipt -Raw|ConvertFrom-Json
        if($gate.schema -ne 1 -or $gate.training_unlocked -isnot [bool] -or !$gate.training_unlocked -or
            $gate.chooser_sha256 -ne $expected[$parentActor] -or $gate.motor_sha256 -ne $expected[$motor] -or
            (Get-FileHash -LiteralPath $gate.replay_evidence).Hash -ne $gate.replay_sha256){throw 'Missing confirmed recoverable frozen continuation'}
        $protocol='assets/research-evidence/pond-flexible-tail-open-water-chooser-v1/protocol.md'
        if($MovingStarts){
            $protocol='assets/research-evidence/pond-flexible-tail-moving-start-chooser-v1/protocol.md'
            $files+=@('assets/research-evidence/pond-flexible-tail-moving-start-chooser-v1/selection-protocol.md',
                     "$proof/moving-geometry.json","$proof/moving-placements.csv")
        }
        $script:bindings=@(Bind-Files ($files+@($protocol,$ReplayReceipt,$gate.replay_evidence)))
    }
    Json "$root/bindings.json" $bindings
    $wall=if($ShoreBoundary -or $ManeuverRoom){1200}else{1220}
    Wait-Native (Start-Native 'training' $native @('fork',$gait,$motor,$starts,"$root/training",'128','1200','0',$parent,$parentTask,'35') $root $wall)
    Assert-Frozen
    $study=Get-Content "$root/training/result.json" -Raw|ConvertFrom-Json
    if($study.stage -ne 'complete' -or $study.updates_completed -ne 128 -or $study.executed_samples -ne 1048576){throw 'Incomplete bounded training session'}
}finally{
    foreach($owned in $children){if(!$owned.finished){Finish-Native $owned}}
}

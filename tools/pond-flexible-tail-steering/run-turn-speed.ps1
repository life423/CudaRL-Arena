param([string]$Output='build/flexible-tail/turn-speed-v1',[string]$ContinueFrom16='')
$ErrorActionPreference='Stop'
Push-Location (Resolve-Path "$PSScriptRoot/../..")
try {
    $root=[IO.Path]::GetFullPath($Output)
    $run=Join-Path $root 'study'
    $train=Join-Path $run training
    $bin=Join-Path $root native/Release
    $trainer=Join-Path $bin pond_flexible_tail_steering_ppo.exe
    $evaluator=Join-Path $bin pond_flexible_tail_steering_evaluate.exe
    $parent=Get-Content 'build/flexible-tail/rate-response-v1/selected.json' -Raw | ConvertFrom-Json
    $live='flexible-tail-preview/live_data'
    $gait="$live/fitted-gait.bin"
    $actor="$live/exploration-motor-88.bin"
    $starts='build/flexible-tail/yaw-beat-v1/capture/train-worlds.bin'
    $turns='build/flexible-tail/yaw-beat-v1/capture/eval-turn-worlds.bin'
    $straight="$live/straight-evaluation-starts.bin"
    $base='build/flexible-tail/whole-beat-steering-v2/training/actor-56.bin'
    $pins=@($actor,$parent.actor,$parent.checkpoint,$gait,$starts,$turns,$straight,$base,$trainer,$evaluator,
        "$live/exploration-chooser-88.bin","$live/exploration-deployment.json",
        'assets/research-evidence/pond-flexible-tail-overlap-v1/data/training/actor-16.bin') | ForEach-Object {Get-FileHash -LiteralPath $_}
    if($parent.update -ne 88 -or $pins[0].Hash -ne $pins[1].Hash -or $pins[0].Hash -ne '01B74A18E83933E41734A29E9B6FB9ABDB9951DC2AB306D4F0CF4505015C561E'){throw 'Wrong parent motor'}
    $cache=Get-Content "$root/native/CMakeCache.txt" -Raw
    if($cache -notmatch 'CUDARL_TURN_SPEED:BOOL=ON'){throw 'Wrong trainer configuration'}
    $direct=$cache -match 'CUDARL_SPEED_ERROR:BOOL=ON'
    $split=$cache -match 'CUDARL_SPLIT_MOTOR:BOOL=ON'
    $study=if($split){'split-motor'}elseif($direct){'speed-error'}else{'rate-response'}
    $target=32
    $origin=88
    if($split){
        if($ContinueFrom16 -or !$direct){throw 'Split comparison requires the protected logical +29 source'}
        $source='assets/research-evidence/pond-flexible-tail-motor-speed-error-v1/continuation/training'
        $meta=Get-Content "$source/actor-13.metadata.json" -Raw|ConvertFrom-Json
        $actor="$source/actor-13.bin"
        $parent.checkpoint="$source/checkpoints/session-13.bin"
        $parent.task=$meta.task_identity
        $origin=13
        if($meta.update -ne $origin -or $meta.sampling_update_origin -ne 688 -or
           (Get-FileHash $actor).Hash -ne 'D735A2B0E61C6341426DA6627B95DCA5358460EF5951B26DF1501E49257F6DEE' -or
           (Get-FileHash $parent.checkpoint).Hash -ne 'F7ABDF2D291951BE4EA1F849E0D8F66BBC4B1C234BC54408B8710D3637838357'){throw 'Wrong +29 parent'}
        $pins+=@(Get-FileHash -LiteralPath $actor,$parent.checkpoint,"$source/actor-13.metadata.json")
    }
    if($ContinueFrom16){
        $prefix=(Resolve-Path "$ContinueFrom16/study").Path
        $state=Get-Content "$prefix/result-16.json" -Raw|ConvertFrom-Json
        if(!$direct -or $state.study -ne $study -or $state.updates_completed -ne 16 -or
            $state.parent_update -ne 88 -or $state.sampled_actions -ne 1048576){throw 'Unexpected continuation'}
        foreach($i in 8,16){
            $receipt=Get-Content "$prefix/exposure-$i.json" -Raw|ConvertFrom-Json
            $samples=@(Import-Csv "$prefix/exposure-$i.csv")
            if($receipt.exit -or ($samples|Measure-Object count -Sum).Sum -ne 524288 -or
               @($samples|Where-Object exact_endpoints -ne 1024).Count){throw 'Unverified prefix'}
        }
        $origin=16
        $target=16
        $actor="$prefix/training/actor-16.bin"
        $parent.checkpoint="$prefix/training/checkpoints/session-16.bin"
        $parent.task=$state.task_identity
        $pins+=@(Get-FileHash -LiteralPath $actor,$parent.checkpoint)
    }
    if(Test-Path $run){throw 'Use a fresh study directory'}
    New-Item $run -ItemType Directory | Out-Null
    $pins | ConvertTo-Json | Set-Content "$run/protected.json"
    function Confirm-StudyInputs {
        foreach($pin in $pins){if((Get-FileHash -LiteralPath $pin.Path).Hash -ne $pin.Hash){throw "Input changed $($pin.Path)"}}
    }
    function Invoke-NativeStudy([string]$label,[string]$exe,[string[]]$params){
        $info=[Diagnostics.ProcessStartInfo]::new($exe)
        $info.WorkingDirectory=(Get-Location).Path
        $info.UseShellExecute=$false
        $info.CreateNoWindow=$true
        $info.RedirectStandardOutput=$true
        $info.RedirectStandardError=$true
        foreach($arg in $params){$info.ArgumentList.Add($arg)}
        $timer=[Diagnostics.Stopwatch]::StartNew()
        $p=[Diagnostics.Process]::Start($info)
        $stdout=$p.StandardOutput.ReadToEndAsync()
        $stderr=$p.StandardError.ReadToEndAsync()
        $timeout=!$p.WaitForExit(20000)
        if($timeout){$p.Kill($true);$p.WaitForExit()}
        $timer.Stop()
        $stdout.Result | Set-Content "$run/$label.out"
        $stderr.Result | Set-Content "$run/$label.err"
        [ordered]@{executable=$exe;arguments=$params;wall_s=$timer.Elapsed.TotalSeconds;exit=$p.ExitCode;timeout=$timeout} | ConvertTo-Json | Set-Content "$run/$label.json"
        Write-Host "$label $($timer.Elapsed.TotalSeconds)s"
        Confirm-StudyInputs
        if($timeout -or $p.ExitCode){throw "Failed $label $($stderr.Result)"}
    }
    function Measure-Skills($model,$u){
        $folder="$run/eval-$u"
        $observer=if($u -eq 0 -and !$ContinueFrom16 -and !$split){'rate-response'}else{$study}
        Invoke-NativeStudy "skills-$u" $evaluator @($gait,$base,$model,$turns,$straight,$folder,'phase-aware',$observer,'supplement','baseline')
        $r=Get-Content "$folder/result.json" -Raw|ConvertFrom-Json
        $rate=@(Import-Csv "$folder/program-probe-windows.csv"|Where-Object {$_.case -like 'rate_*' -and $_.motion_pass -eq 1}).Count
        Write-Host "update $u swim=$($r.candidate_straight_retention) launch=$($r.candidate_from_rest_passes) gentle=$($r.candidate_main_15_passes) moderate=$($r.candidate_main_30_passes) rate=$rate"
        if($r.global_faults -or $r.candidate_straight_retention -ne 12 -or $r.candidate_from_rest_passes -ne 8 -or !$r.all_inactive_commands_exact){throw 'Stopped for retention or native failure'}
    }
    $bindings=@($study,'baseline',$parent.checkpoint,$parent.task)
    if(!$split){Measure-Skills $actor 0}
    Invoke-NativeStudy 'verify' $trainer (@('verify-program',$gait,$actor,$starts,"$run/verification",'20')+$bindings)
    if(!(Get-Content "$run/verification/verification.json" -Raw|ConvertFrom-Json).pass){throw 'No byte-exact resume'}
    if($split){
        $fork=Get-Content "$run/verification/fork-equivalence.json" -Raw|ConvertFrom-Json
        if(!$fork.split_projection_exact -or !$fork.steering_mean_exact -or !$fork.actor_adam_reset -or
            $fork.sampling_update_origin -ne 701){throw 'Wrong split initialization'}
        Measure-Skills "$run/verification/actor-0.bin" 0
    }
    foreach($u in 8,16,24,32){
        if($u -gt $target){break}
        $mode=if($u -eq 8){'program'}else{'resume-program'}
        Invoke-NativeStudy "train-$u" $trainer (@($mode,$gait,$actor,$starts,$train,"$target",'80')+$bindings)
        Copy-Item "$train/result.json" "$run/result-$u.json"
        $r=Get-Content "$run/result-$u.json" -Raw|ConvertFrom-Json
        if($r.updates_completed -ne $u -or $r.sampled_actions -ne $u*65536 -or $r.parent_update -ne $origin -or $r.worlds -ne 1024){throw 'Stopped for incomplete batch'}
        if(!(Get-Content "$train/gpu-skip-$u.json" -Raw|ConvertFrom-Json).exact_before_and_after){throw 'Unverified frozen contribution'}
        if($split){
            $metadata=Get-Content "$train/actor-$u.metadata.json" -Raw|ConvertFrom-Json
            if((Get-FileHash "$run/verification/actor-0.bin").Hash -ne (Get-FileHash "$train/actor-0.bin").Hash -or
                $metadata.weight_format -ne 'FTYO5' -or $metadata.feature_schema -ne 4 -or
                $r.study_actor_steps -ne $r.optimizer_steps -or $r.imported_actor_steps -ne 0 -or
                $r.sampling_update_origin -ne 701){throw 'Incorrect split fork'}
        }elseif($direct){
            $fork=Get-Content "$train/fork-equivalence.json" -Raw|ConvertFrom-Json
            $metadata=Get-Content "$train/actor-0.metadata.json" -Raw|ConvertFrom-Json
            if($ContinueFrom16 -and (!$fork.actor_parameter_transfer_exact -or
               (Get-FileHash "$train/actor-0.bin").Hash -ne (Get-FileHash $actor).Hash)){throw 'Changed continuation actor'}
            if(!$fork.pass -or !$fork.deterministic_controller_means_exact -or (!$ContinueFrom16 -and $fork.zeroed_actor_column -ne 17) -or
               $metadata.weight_format -ne 'FTYO4' -or $metadata.feature_schema -ne 3){throw 'Incorrect direct speed fork'}
        }elseif((Get-FileHash "$train/actor-0.bin").Hash -ne $pins[0].Hash){throw 'Incorrect initial actor'}
        Measure-Skills "$train/actor-$u.bin" $u
    }
    Confirm-StudyInputs
} finally { Pop-Location }

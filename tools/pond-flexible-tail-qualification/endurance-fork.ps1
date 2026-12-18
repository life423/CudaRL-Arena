# Reproduce the selected stop in an offline build with the original evaluator.
param([string]$Name='replay')
$ErrorActionPreference='Stop'
if($Name -notmatch '^[a-zA-Z0-9_-]+$'){throw 'Expected a new experiment folder name'}
$root=(Resolve-Path "$PSScriptRoot/../..").Path
Push-Location $root
try{
    $old='assets/research-evidence/pond-flexible-tail-overlap-v1'
    $base='assets/research-evidence/pond-flexible-tail-overlap-escape-v1'
    $out="$base/$Name"
    $build='build/flexible-tail/overlap-escape-v1'
    $native='build/flexible-tail/straight-credit-v1/native'
    $src='tools/pond-flexible-tail-chooser'
    $trace="$old/continuous/traces/endurance_godot_rest.csv"
    $pins=(Get-Content "$old/continuous.receipt.json" -Raw|ConvertFrom-Json).inputs
    function Confirm-ForkInputs {
        foreach($file in $pins){
            if((Get-FileHash -LiteralPath $file.file).Hash -ne $file.sha256){throw $file.file}
        }
    }
    if(Test-Path $out){throw 'Existing fork results'}
    New-Item -ItemType Directory -Force $build,$base|Out-Null
    Confirm-ForkInputs
    if((Get-FileHash "$src/rate-evaluate.cpp").Hash -ne '1C1AA29FAACCBC5FC8922594CB4D00793160EEA3FAD4493991234B605378F9BF'){throw 'Evaluator changed'}
    $source=Get-Content "$src/rate-evaluate.cpp" -Raw
    function Add-ForkHook([string]$anchor,[string]$replacement){
        if([regex]::Matches($script:source,[regex]::Escape($anchor)).Count -ne 1){throw $anchor}
        $script:source=$script:source.Replace($anchor,$replacement)
    }
    Add-ForkHook 'Case run_case(Start start,' @'
#include "endurance-fork.h"
Case run_case(Start start,
'@
    Add-ForkHook '    while (row.complete_controls < limit_control) {' @'
    fork_test::restore(world,row,coverage,motion_window_start,last_motion_window_control,last_bearing);
    while (row.complete_controls < limit_control) {
'@
    Add-ForkHook '            if (!chooser::accept(world, choice)) {' @'
            choice=fork_test::at_decision(world,row,coverage,motion_window_start,last_motion_window_control,last_bearing,measured_gap(),choice);
            if (!chooser::accept(world, choice)) {
'@
    Add-ForkHook 'larger_pond, requested_controls);' 'larger_pond, requested_controls,false,fork_test::Gap{});'
    Add-ForkHook '    row.pass = meets_motion_gates(row,horizon_s,cell_floor);' @'
    fork_test::record(world,row,-1,-1,measured_gap());
    row.pass = meets_motion_gates(row,horizon_s,cell_floor);
'@
    Add-ForkHook 'int evaluate_coverage(const Models& models,' @'
#include "endurance-fork.cpp"
int evaluate_coverage(const Models& models,
'@
    Add-ForkHook '        if(signal)return learning_signal::run' @'
        if(coverage)return fork_test::run(models,argv[5],"assets/research-evidence/pond-flexible-tail-overlap-v1/continuous/traces/endurance_godot_rest.csv");
        if(signal)return learning_signal::run
'@
    [IO.File]::WriteAllText("$root/$build/fork.cpp",$source)
    $defines=([xml](Get-Content "$native/split_chooser_eval.vcxproj" -Raw)).Project.ItemDefinitionGroup.ClCompile.PreprocessorDefinitions[0].Split(';')|Where-Object {$_ -like 'CUDARL_*'}|ForEach-Object {"/D$_"}
    if($defines.Count -ne 11){throw 'Unexpected evaluator configuration'}
    Push-Location $build
    try{
        & cmd.exe /d /c "call ""C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\Common7\Tools\VsDevCmd.bat"" -arch=x64 -no_logo && cl /nologo /std:c++17 /EHsc /O2 /MD /DNDEBUG /fp:precise $defines /I../../../src /I../../../src/nn /I../straight-credit-v1/native /I../../../$src fork.cpp ../../../src/core/checkpoint.cpp"
        if($LASTEXITCODE){throw 'Compilation failed'}
    }finally{Pop-Location}
    $inputs=$pins[1..4]|ForEach-Object {$_.file}
    $timer=[Diagnostics.Stopwatch]::StartNew()
    & "$build/fork.exe" @inputs $out 0 --continuous-coverage
    $code=$LASTEXITCODE
    $timer.Stop()
    Confirm-ForkInputs
    if($code){throw "Replay failed $code"}
    $sha=(Get-FileHash $trace).Hash
    if((Get-FileHash "$out/traces/endurance_godot_rest.csv").Hash -ne $sha){throw 'Factual mismatch'}
    [ordered]@{inputs=$pins;trace=$sha;executable=(Get-FileHash "$build/fork.exe").Hash;wall_s=$timer.Elapsed.TotalSeconds;optimizer_steps=0;decisions=(Import-Csv "$out/branches.csv").Count/15;branches=(Get-FileHash "$out/branches.csv").Hash}|ConvertTo-Json -Depth 5|Set-Content "$out/receipt.json"
}finally{Pop-Location}

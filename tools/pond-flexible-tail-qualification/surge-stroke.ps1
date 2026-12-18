param([string]$Name='trace',[switch]$Reuse)
$ErrorActionPreference='Stop'
if($Name -notmatch '^[a-zA-Z0-9_-]+$'){throw 'Invalid output name'}
Push-Location (Resolve-Path "$PSScriptRoot/../..")
try{
    $src='tools/pond-flexible-tail-chooser'
    $build='build/flexible-tail/surge-stroke-v1'
    $output="$build/$Name"
    if(Test-Path $output){throw 'Preserve existing results'}
    $study='assets/research-evidence/pond-flexible-tail-motor-speed-error-v1'
    $pins=(Get-Content "$study/continuation/surge/receipt.json" -Raw | ConvertFrom-Json).inputs[1..4]
    $candidate="$study/continuation/training/actor-13.bin"
    $source=((Get-Content "$study/continuation/feedback-probe/probe.json" -Raw | ConvertFrom-Json).links | Where-Object id -eq 29).source
    $pins+=@([PSCustomObject]@{file=$candidate;sha256=$source})
    function Confirm-SurgeStrokeInputs {
        foreach($p in $pins){if((Get-FileHash -LiteralPath $p.file).Hash -ne $p.sha256){throw "Hash changed $($p.file)"}}
    }
    Confirm-SurgeStrokeInputs
    New-Item -ItemType Directory -Force $build | Out-Null
    $native='build/flexible-tail/straight-credit-v1/native'
    $defines=([xml](Get-Content "$native/split_chooser_eval.vcxproj" -Raw)).Project.ItemDefinitionGroup.ClCompile.PreprocessorDefinitions[0].Split(';')|Where-Object {$_ -like 'CUDARL_*'}|ForEach-Object {"/D$_"}
    if($defines.Count -ne 11){throw 'Unexpected evaluator configuration'}
    if(!$Reuse){
        Push-Location $build
        try{
            & cmd.exe /d /c "call ""C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\Common7\Tools\VsDevCmd.bat"" -arch=x64 -no_logo && cl /nologo /std:c++17 /EHsc /O2 /MD /DNDEBUG /fp:precise $defines /DCUDARL_SPEED_ERROR=1 /I../../../src /I../../../src/nn /I../straight-credit-v1/native /I../../../$src ../../../$src/surge-stroke.cpp ../../../src/core/checkpoint.cpp"
            if($LASTEXITCODE){throw 'Compilation failed'}
        }finally{Pop-Location}
    }
    $exe="$build/surge-stroke.exe"
    $timer=[Diagnostics.Stopwatch]::StartNew()
    $proc=Start-Process -FilePath $exe -ArgumentList (@($pins.file)+@($output)) -WindowStyle Hidden -PassThru -RedirectStandardError "$build/$Name.err" -RedirectStandardOutput "$build/$Name.log"
    $timeout=!$proc.WaitForExit(20000)
    if($timeout){$proc.Kill();$proc.WaitForExit()}
    $timer.Stop()
    Confirm-SurgeStrokeInputs
    [ordered]@{inputs=$pins;source=(Get-FileHash "$src/surge-stroke.cpp").Hash;executable=(Get-FileHash $exe).Hash;elapsed_s=$timer.Elapsed.TotalSeconds;timeout=$timeout;exit=$proc.ExitCode;optimizer_steps=0}|ConvertTo-Json -Depth 5|Set-Content "$build/$Name.json"
    Get-Content "$build/$Name.log","$build/$Name.err"
    if($timeout -or $proc.ExitCode){throw 'Invalid diagnostic run'}
}finally{Pop-Location}

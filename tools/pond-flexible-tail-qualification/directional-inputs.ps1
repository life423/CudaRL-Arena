param([ValidateRange(0,6)][int]$Batch=0,[switch]$Reuse,[string]$Name)
$exe=if($Batch -eq 6){'directional-sw'}else{'directional-inputs'}
if(!$Name){$Name="part-$Batch"}
$ErrorActionPreference='Stop'
if($Name -notmatch '^[a-zA-Z0-9_-]+$'){throw 'Expected a new folder name'}
$root=(Resolve-Path "$PSScriptRoot/../..").Path
Push-Location $root
try{
    $old='assets/research-evidence/pond-flexible-tail-overlap-v1'
    $base='assets/research-evidence/pond-flexible-tail-directional-inputs-v1'
    $out="$base/$Name"
    $build='build/flexible-tail/directional-inputs-v1'
    $native='build/flexible-tail/straight-credit-v1/native'
    $src='tools/pond-flexible-tail-chooser'
    $pins=(Get-Content "$old/continuous.receipt.json" -Raw|ConvertFrom-Json).inputs
    function Confirm-DirectionInputs {
        foreach($file in $pins){
            if((Get-FileHash -LiteralPath $file.file).Hash -ne $file.sha256){throw $file.file}
        }
    }
    if(Test-Path $out){throw 'Existing results'}
    New-Item -ItemType Directory -Force $build,$base|Out-Null
    Confirm-DirectionInputs
    $defines=([xml](Get-Content "$native/split_chooser_eval.vcxproj" -Raw)).Project.ItemDefinitionGroup.ClCompile.PreprocessorDefinitions[0].Split(';')|Where-Object {$_ -like 'CUDARL_*'}|ForEach-Object {"/D$_"}
    if($defines.Count -ne 11){throw 'Unexpected evaluator configuration'}
    if(!$Reuse){
    Push-Location $build
    try{
        & cmd.exe /d /c "call ""C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\Common7\Tools\VsDevCmd.bat"" -arch=x64 -no_logo && cl /nologo /std:c++17 /EHsc /O2 /MD /DNDEBUG /fp:precise $defines /I../../../src /I../../../src/nn /I../straight-credit-v1/native /I../../../$src ../../../$src/$exe.cpp ../../../src/core/checkpoint.cpp"
        if($LASTEXITCODE){throw 'Compilation failed'}
    }finally{Pop-Location}
    }
    $inputs=$pins[1..4]|ForEach-Object {$_.file}
    $timer=[Diagnostics.Stopwatch]::StartNew()
    $proc=Start-Process -FilePath "$build/$exe.exe" -ArgumentList (@($inputs)+@($out,$Batch)) -WindowStyle Hidden -PassThru -RedirectStandardError "$build/$Name.err" -RedirectStandardOutput "$build/$Name.log"
    if(!$proc.WaitForExit(20000)){$proc.Kill();$proc.WaitForExit();throw "20s timeout in $Name"}
    $code=$proc.ExitCode
    Get-Content "$build/$Name.log"
    if($code){Get-Content "$build/$Name.err"}
    $timer.Stop()
    Confirm-DirectionInputs
    if($code){throw "Replay failed $code"}
    [ordered]@{batch=$Batch;inputs=$pins;executable=(Get-FileHash "$build/$exe.exe").Hash;source=(Get-FileHash "$src/$exe.cpp").Hash;wall_s=$timer.Elapsed.TotalSeconds;optimizer_steps=0}|ConvertTo-Json -Depth 5|Set-Content "$out/receipt.json"
}finally{Pop-Location}

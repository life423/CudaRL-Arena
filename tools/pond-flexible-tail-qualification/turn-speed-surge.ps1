param([switch]$Reuse,[string]$Name='surge',[ValidateSet('turn-speed-v1','motor-diversity-v1','motor-speed-error-v1','motor-split-v1')][string]$Study='turn-speed-v1',[int[]]$Updates=@(),[switch]$Continuation)
$exe='turn-speed-surge'
$ErrorActionPreference='Stop'
if($Name -notmatch '^[a-zA-Z0-9_-]+$'){throw 'Expected a new folder name'}
$root=(Resolve-Path "$PSScriptRoot/../..").Path
Push-Location $root
try{
    $old='assets/research-evidence/pond-flexible-tail-overlap-v1'
    $base="assets/research-evidence/pond-flexible-tail-$Study"
    $build="build/flexible-tail/$Study"
    $run=if($Continuation){"$build/verified-continuation"}else{$build}
    $out="$run/study/$Name"
    $binary=if($Name -eq 'timeline'){"$exe-trace"}else{$exe}
    $extra=@()
    if($Continuation){
        $initial="$build/study/training/actor-16.bin"
        if($Study -ne 'motor-speed-error-v1' -or (Get-FileHash $initial).Hash -ne
            (Get-FileHash "$run/study/training/actor-0.bin").Hash){throw 'Wrong continuation'}
        $extra=@('--continued-from',$initial)
    }
    $native='build/flexible-tail/straight-credit-v1/native'
    $src='tools/pond-flexible-tail-chooser'
    $pins=(Get-Content "$old/continuous.receipt.json" -Raw|ConvertFrom-Json).inputs
    $split=$Study -eq 'motor-split-v1'
    if($split){
        $source='assets/research-evidence/pond-flexible-tail-motor-speed-error-v1/continuation/training/actor-13.bin'
        $pins+=@([PSCustomObject]@{file=$source;sha256='D735A2B0E61C6341426DA6627B95DCA5358460EF5951B26DF1501E49257F6DEE'})
        $extra=@('--split-parent',$source)
        if(!$Updates.Count){
            $last=(Get-Content "$run/study/training/result.json" -Raw|ConvertFrom-Json).updates_completed
            $Updates=@(0,8,16,24,32 | Where-Object {$_ -le $last})
        }
    }
    function Confirm-SurgeInputs {
        foreach($file in $pins){
            if((Get-FileHash -LiteralPath $file.file).Hash -ne $file.sha256){throw $file.file}
        }
    }
    if(Test-Path $out){throw 'Existing results'}
    New-Item -ItemType Directory -Force $build,$base|Out-Null
    Confirm-SurgeInputs
    $defines=([xml](Get-Content "$native/split_chooser_eval.vcxproj" -Raw)).Project.ItemDefinitionGroup.ClCompile.PreprocessorDefinitions[0].Split(';')|Where-Object {$_ -like 'CUDARL_*'}|ForEach-Object {"/D$_"}
    if($defines.Count -ne 11){throw 'Unexpected evaluator configuration'}
    if($Study -eq 'motor-speed-error-v1' -or $split){$defines+='/DCUDARL_SPEED_ERROR=1'}
    if($split){$defines+='/DCUDARL_SPLIT_MOTOR=1'}
    if(!$Reuse){
    Push-Location $build
    try{
        $destination=if($Continuation){"/Fe:verified-continuation/$exe.exe /Fo:verified-continuation/"}else{''}
        if($Name -eq 'timeline'){
            $prefix=if($Continuation){'verified-continuation/'}else{''}
            $destination="/Fe:$prefix$binary.exe"
        }
        & cmd.exe /d /c "call ""C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\Common7\Tools\VsDevCmd.bat"" -arch=x64 -no_logo && cl /nologo /std:c++17 /EHsc /O2 /MD /DNDEBUG /fp:precise $destination $defines /I../../../src /I../../../src/nn /I../straight-credit-v1/native /I../../../$src ../../../$src/$exe.cpp ../../../src/core/checkpoint.cpp"
        if($LASTEXITCODE){throw 'Compilation failed'}
    }finally{Pop-Location}
    }
    $inputs=$pins[1..4]|ForEach-Object {$_.file}
    $timer=[Diagnostics.Stopwatch]::StartNew()
    $proc=Start-Process -FilePath "$run/$binary.exe" -ArgumentList (@($inputs)+@($out,"$run/study/training")+$extra+@($Updates)) -WindowStyle Hidden -PassThru -RedirectStandardError "$run/$Name.err" -RedirectStandardOutput "$run/$Name.log"
    if(!$proc.WaitForExit(20000)){$proc.Kill();$proc.WaitForExit();throw "20s timeout in $Name"}
    $code=$proc.ExitCode
    Get-Content "$run/$Name.log"
    if($code){Get-Content "$run/$Name.err"}
    $timer.Stop()
    Confirm-SurgeInputs
    if($code){throw "Replay failed $code"}
    [ordered]@{inputs=$pins;updates=$Updates;continuation=$extra;executable=(Get-FileHash "$run/$binary.exe").Hash;source=(Get-FileHash "$src/$exe.cpp").Hash;wall_s=$timer.Elapsed.TotalSeconds;optimizer_steps=0}|ConvertTo-Json -Depth 5|Set-Content "$out/receipt.json"
}finally{Pop-Location}

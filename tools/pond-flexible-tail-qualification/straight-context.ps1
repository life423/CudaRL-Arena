# Read-only split-2 replay with observation logging. Never change the evaluator used in qualification.
$ErrorActionPreference='Stop'
$repo=(Resolve-Path "$PSScriptRoot/../..").Path
$build=Join-Path $repo 'build/flexible-tail/straight-credit-v1'
$src=Join-Path $repo 'tools/pond-flexible-tail-chooser'
$evidence=Join-Path $repo 'assets/research-evidence'
$archive=Join-Path $evidence 'pond-flexible-tail-pond-map-v1'
$files=(Get-Content "$archive/split.receipt.json" -Raw|ConvertFrom-Json).inputs
$work=New-Item -ItemType Directory -Path "$build/context"
foreach($file in $files[1..5]){
    if((Get-FileHash (Join-Path $repo $file.file)).Hash -ne $file.sha256){throw $file.file}
}
$source=Get-Content "$src/rate-evaluate.cpp" -Raw
function Add-ObservationLog([string]$key,[string]$code){
    if([regex]::Matches($script:source,[regex]::Escape($key)).Count -ne 1){throw $key}
    $script:source=$script:source.Replace($key,$key+[Environment]::NewLine+$code)
}
Add-ObservationLog 'Case row{start, horizon_s};' @'
    std::ofstream log_obs(output/(std::string(start.name)+"-observations.csv"));
    log_obs.exceptions(std::ios::badbit|std::ios::failbit);
    log_obs<<"control,near_right,near_ahead,near_left,far_right,far_ahead,far_left,sector_right,sector_ahead,sector_left\n"<<std::setprecision(9);
'@
Add-ObservationLog 'actor.forward(input, 1);' @'
            log_obs<<row.complete_controls;
            for(int j:{18,19,20,21,22,23,32,33,34})log_obs<<','<<input[j];
            log_obs<<'\n';
'@
[IO.File]::WriteAllText("$work/context.cpp",$source)
$defines=([xml](Get-Content "$build/native/split_chooser_eval.vcxproj" -Raw)).Project.ItemDefinitionGroup.ClCompile.PreprocessorDefinitions[0].Split(';') | Where-Object {$_ -like 'CUDARL_*'} | ForEach-Object {"/D$_"}
if($defines.Count -ne 11){throw "Unexpected evaluator flags $defines"}
Push-Location $work
try{
    & cmd.exe /d /c "call ""C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\Common7\Tools\VsDevCmd.bat"" -arch=x64 -no_logo && cl /nologo /std:c++17 /EHsc /O2 /MD /DNDEBUG /fp:precise $defines /I../../../../src /I../../../../src/nn /I../native /I../../../../tools/pond-flexible-tail-chooser context.cpp ../../../../src/core/checkpoint.cpp"
    if($LASTEXITCODE){throw "Compilation failed"}
}finally{Pop-Location}
$inputs=$files[1..4]|ForEach-Object {Join-Path $repo $_.file}
$target="$work/replay"
& "$work/context.exe" @inputs $target 0 --continuous-coverage
if($LASTEXITCODE -ne 1){throw 'Expected the original 80% coverage gate failure'}
foreach($f in Get-ChildItem "$archive/split/traces/*.csv"){
    if((Get-FileHash $f.FullName).Hash -ne (Get-FileHash "$target/traces/$($f.Name)").Hash){throw "Replay mismatch $f"}
}
$dest=New-Item -ItemType Directory -Path "$evidence/pond-flexible-tail-straight-credit-v1/observations"
Copy-Item "$target/*-observations.csv" $dest
Write-Output 'All four split-2 trace hashes match.'

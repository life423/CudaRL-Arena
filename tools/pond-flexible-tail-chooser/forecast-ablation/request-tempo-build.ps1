$ErrorActionPreference='Stop'
$root=(Resolve-Path "$PSScriptRoot/../../..").Path
$b="$root/build/flexible-tail/request-tempo-v1"
$tap="$root/build/flexible-tail/head-tail-replay-v1"
if(!(Test-Path "$tap/fresh-context.inc")){ & "$PSScriptRoot/head-tail-build.ps1" }
[void][IO.Directory]::CreateDirectory($b)
Copy-Item "$tap/fresh-context.inc" "$b/fresh-context.inc"
function Before($file,$marker){
    $s=Get-Content "$PSScriptRoot/$file" -Raw
    $i=$s.IndexOf($marker)
    if($i -lt 0){throw "Missing source marker in $file"}
    return $s.Substring(0,$i)
}
$entry=(Before 'fresh.cpp' '    auto init=output(').Replace('namespace fresh {','namespace fresh { void open_water(Models&,const fs::path&,uint32_t,int,int,int); void shore(Models&,bank_swap::World,const fs::path&);')
$entry=$entry.Replace('    auto draw=', '    if(family>=3){ open_water(m,dir,seed,depth,family,sign);return 0;} auto draw=')
$parts=@($entry,'shore(m,w,dir);return 0;} }',(Before 'sweep.cpp.inc' 'void study_sweep('),'}',(Before 'causal-clock.cpp.inc' 'void diagnose('),'}',(Get-Content "$PSScriptRoot/request-tempo.cpp.inc" -Raw))
$parts -join "`n" | Set-Content "$b/tempo.cpp"
(Get-Content "$tap/flags.rsp") -replace '^trace.cpp$','tempo.cpp' -replace '^/Fe:trace.exe$','/Fe:tempo.exe' | Set-Content -Encoding ascii "$b/flags.rsp"
$vc=[Environment]::GetFolderPath('ProgramFilesX86')+'/Microsoft Visual Studio/2022/BuildTools/VC/Auxiliary/Build/vcvars64.bat'
Push-Location $b
try { & cmd /d /c ('call "'+$vc+'" >nul && cl @flags.rsp'); if($LASTEXITCODE){throw 'Build failed'} } finally {Pop-Location}

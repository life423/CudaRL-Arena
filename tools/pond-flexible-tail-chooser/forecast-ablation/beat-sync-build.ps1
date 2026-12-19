$ErrorActionPreference='Stop'
$root=(Resolve-Path "$PSScriptRoot/../../..").Path
$b="$root/build/flexible-tail/beat-sync-v1"
$tap="$root/build/flexible-tail/head-tail-replay-v1"
if(!(Test-Path "$tap/rl/flexible_tail_transition.h")){ & "$PSScriptRoot/head-tail-build.ps1" }
[void][IO.Directory]::CreateDirectory($b)
Copy-Item "$tap/fresh-context.inc" "$b/fresh-context.inc"
function Before($file,$marker){
    $s=Get-Content "$PSScriptRoot/$file" -Raw
    $i=$s.IndexOf($marker)
    if($i -lt 0){throw "Missing source marker in $file"}
    return $s.Substring(0,$i)
}
$entry=(Before 'fresh.cpp' '    auto init=output(').Replace('namespace fresh {','namespace fresh { void diagnose(Models&,bank_swap::World,const fs::path&);')
$parts=@($entry,'diagnose(m,w,dir);return 0;} }',(Before 'head-tail.cpp.inc' 'void inspect('),'}',(Before 'sweep.cpp.inc' 'void study_sweep('),'}',(Before 'eight-stops.cpp.inc' 'void diagnose('),'}',(Before 'orientation-swap.cpp.inc' 'void diagnose('),'}',(Get-Content "$PSScriptRoot/beat-sync.cpp.inc" -Raw))
$parts -join "`n" | Set-Content "$b/inspect.cpp"
(Get-Content "$tap/flags.rsp") -replace '^trace.cpp$','inspect.cpp' -replace '^/Fe:trace.exe$','/Fe:inspect.exe' | Set-Content -Encoding ascii "$b/flags.rsp"
$vc=[Environment]::GetFolderPath('ProgramFilesX86')+'/Microsoft Visual Studio/2022/BuildTools/VC/Auxiliary/Build/vcvars64.bat'
Push-Location $b
try { & cmd /d /c ('call "'+$vc+'" >nul && cl @flags.rsp'); if($LASTEXITCODE){throw 'Build failed'} } finally {Pop-Location}



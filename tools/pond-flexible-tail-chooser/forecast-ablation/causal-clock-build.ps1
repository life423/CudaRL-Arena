$ErrorActionPreference='Stop'
$root=(Resolve-Path "$PSScriptRoot/../../..").Path
$prev="$root/build/flexible-tail/forecast-fresh-v1"
$old="$root/build/flexible-tail/forecast-ablation-v1"
if(!(Test-Path "$prev/fresh-context.inc")){ & "$PSScriptRoot/fresh-build.ps1" }
$b="$root/build/flexible-tail/causal-clock-v1"
[void][IO.Directory]::CreateDirectory($b)
Copy-Item "$prev/fresh-context.inc" "$b/fresh-context.inc"
$source=Get-Content "$PSScriptRoot/fresh.cpp" -Raw
$begin=$source.IndexOf('    auto init=output(')
if($begin -lt 0){throw 'Original approach construction missing'}
($source.Substring(0,$begin).Replace('namespace fresh {','namespace fresh { void diagnose(Models&,bank_swap::World,const fs::path&);')+"diagnose(m,w,dir);return 0;} }`n"+((Get-Content "$PSScriptRoot/sweep.cpp.inc" -Raw).Split(@('void study_sweep('),[StringSplitOptions]::None)[0] + "}
" + (Get-Content "$PSScriptRoot/causal-clock.cpp.inc" -Raw))) | Set-Content "$b/sweep.cpp"
$tap="$root/build/flexible-tail/head-tail-replay-v1"
if(!(Test-Path "$tap/rl/flexible_tail_transition.h")){ & "$PSScriptRoot/head-tail-build.ps1" }
$flags=@(('/I"'+$tap+'"'))+((Get-Content "$old/flags.rsp") -replace '^replay.cpp$','sweep.cpp' -replace '^/Fe:replay.exe$','/Fe:sweep.exe')
$flags | Set-Content -Encoding ascii "$b/flags.rsp"
$vc=[Environment]::GetFolderPath('ProgramFilesX86')+'/Microsoft Visual Studio/2022/BuildTools/VC/Auxiliary/Build/vcvars64.bat'
Push-Location $b
try { & cmd /d /c ('call "'+$vc+'" >nul && cl @flags.rsp'); if($LASTEXITCODE){throw 'Build failed'} } finally {Pop-Location}


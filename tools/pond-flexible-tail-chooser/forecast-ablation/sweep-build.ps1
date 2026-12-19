param([switch]$NativeOutcomes)
$ErrorActionPreference='Stop'
$root=(Resolve-Path "$PSScriptRoot/../../..").Path
$prev="$root/build/flexible-tail/forecast-fresh-v1"
$old="$root/build/flexible-tail/forecast-ablation-v1"
if(!(Test-Path "$prev/fresh-context.inc")){ & "$PSScriptRoot/fresh-build.ps1" }
$leaf=if($NativeOutcomes){'sweep-native-v1'}else{'sweep-v1'}
$b="$root/build/flexible-tail/$leaf"
$impl=if($NativeOutcomes){'sweep-native.cpp.inc'}else{'sweep.cpp.inc'}
[void][IO.Directory]::CreateDirectory($b)
Copy-Item "$prev/fresh-context.inc" "$b/fresh-context.inc"
$source=Get-Content "$PSScriptRoot/fresh.cpp" -Raw
$begin=$source.IndexOf('    auto init=output(')
if($begin -lt 0){throw 'Original approach construction missing'}
($source.Substring(0,$begin).Replace('namespace fresh {','namespace fresh { void study_sweep(Models&,bank_swap::World,const fs::path&,uint32_t);')+"study_sweep(m,w,dir,seed);return 0;} }`n"+(Get-Content "$PSScriptRoot/$impl" -Raw)) | Set-Content "$b/sweep.cpp"
$tap="$root/build/flexible-tail/head-tail-replay-v1"
if(!(Test-Path "$tap/rl/flexible_tail_transition.h")){ & "$PSScriptRoot/head-tail-build.ps1" }
$flags=@(('/I"'+$tap+'"'))+((Get-Content "$old/flags.rsp") -replace '^replay.cpp$','sweep.cpp' -replace '^/Fe:replay.exe$','/Fe:sweep.exe')
$flags | Set-Content -Encoding ascii "$b/flags.rsp"
$vc=[Environment]::GetFolderPath('ProgramFilesX86')+'/Microsoft Visual Studio/2022/BuildTools/VC/Auxiliary/Build/vcvars64.bat'
Push-Location $b
try { & cmd /d /c ('call "'+$vc+'" >nul && cl @flags.rsp'); if($LASTEXITCODE){throw 'Build failed'} } finally {Pop-Location}

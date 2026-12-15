$ErrorActionPreference='Stop'
$root=(Resolve-Path "$PSScriptRoot/../../..").Path
$prev="$root/build/flexible-tail/forecast-fresh-v1"
$old="$root/build/flexible-tail/forecast-ablation-v1"
if(!(Test-Path "$prev/fresh-context.inc")){ & "$PSScriptRoot/fresh-build.ps1" }
$b="$root/build/flexible-tail/head-tail-replay-v1"
[void][IO.Directory]::CreateDirectory("$b/rl")
# Only the offline binary has these taps. The native rejected pose is captured before the early return.
$transition=Get-Content "$root/src/rl/flexible_tail_transition.h" -Raw
$needle='result.min_gap_m = fminf(result.min_gap_m, gap);'
if(!$transition.Contains($needle)){throw 'Guard hook missing'}
$transition.Replace('struct TurnStep {','inline thread_local void (*inspect_pose)(const physics::BodyState&, const Snapshot&,float)=nullptr; struct TurnStep {').Replace($needle,"if(inspect_pose)inspect_pose(world.body,pose,gap); $needle") | Set-Content "$b/rl/flexible_tail_transition.h"
$forecast=Get-Content "$old/rl/flexible_tail_dual_forecast.h" -Raw
$needle='if(estimate<minimum){minimum=estimate;'
if(!$forecast.Contains($needle)){throw 'Forecast hook missing'}
$forecast.Replace('struct Trial {','struct Trial {int nominated=-1;').Replace($needle,'if(estimate<minimum){if(trial.active)trial.nominated=step;minimum=estimate;') | Set-Content "$b/rl/flexible_tail_dual_forecast.h"
Copy-Item "$prev/fresh-context.inc" "$b/fresh-context.inc"
$source=Get-Content "$PSScriptRoot/fresh.cpp" -Raw
$begin=$source.IndexOf('    auto init=output(')
if($begin -lt 0){throw 'Original approach construction unavailable'}
($source.Substring(0,$begin).Replace('namespace fresh {','namespace fresh { void inspect(Models&,bank_swap::World,const fs::path&);')+"inspect(m,w,dir);return 0;} }`n"+(Get-Content "$PSScriptRoot/head-tail.cpp.inc" -Raw)) | Set-Content "$b/trace.cpp"
$flags=@(('/I"'+$b+'"'))+((Get-Content "$old/flags.rsp") -replace '^replay.cpp$','trace.cpp' -replace '^/Fe:replay.exe$','/Fe:trace.exe')
$flags | Set-Content -Encoding ascii "$b/flags.rsp"
$vc=[Environment]::GetFolderPath('ProgramFilesX86')+'/Microsoft Visual Studio/2022/BuildTools/VC/Auxiliary/Build/vcvars64.bat'
Push-Location $b
try { & cmd /d /c ('call "'+$vc+'" >nul && cl @flags.rsp'); if($LASTEXITCODE){throw 'Build failed'} } finally {Pop-Location}


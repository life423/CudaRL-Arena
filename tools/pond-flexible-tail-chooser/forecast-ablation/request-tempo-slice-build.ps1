$ErrorActionPreference='Stop'
$root=(Resolve-Path "$PSScriptRoot/../../..").Path
$b="$root/build/flexible-tail/request-tempo-v1"
if(!(Test-Path "$b/tempo.cpp")){ & "$PSScriptRoot/request-tempo-build.ps1" }
$source=Get-Content "$b/tempo.cpp" -Raw
$needle='df::trial={};df::trial.active=true;df::trial.action=a;df::trial.pulse=p;'
if(($source.Split(@($needle),[StringSplitOptions]::None)).Length -ne 2){throw 'Could not isolate shoreline action loop'}
$source.Replace($needle,'if(a/3!=std::stoi(std::getenv("TEMPO_ACTION_GROUP")))continue; '+$needle) | Set-Content "$b/tempo-slice.cpp"
(Get-Content "$b/flags.rsp") -replace '^tempo.cpp$','tempo-slice.cpp' -replace '^/Fe:tempo.exe$','/Fe:tempo-slice.exe' | Set-Content -Encoding ascii "$b/slice.rsp"
$vc=[Environment]::GetFolderPath('ProgramFilesX86')+'/Microsoft Visual Studio/2022/BuildTools/VC/Auxiliary/Build/vcvars64.bat'
Push-Location $b
try { & cmd /d /c ('call "'+$vc+'" >nul && cl @slice.rsp'); if($LASTEXITCODE){throw 'Build failed'} } finally {Pop-Location}

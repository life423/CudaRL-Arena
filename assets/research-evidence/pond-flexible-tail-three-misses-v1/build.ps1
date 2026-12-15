$ErrorActionPreference='Stop'
$root=(Resolve-Path "$PSScriptRoot/../../..").Path
$tools="$root/tools/pond-flexible-tail-chooser/forecast-ablation"
$tap="$root/build/flexible-tail/head-tail-replay-v1"
$b="$PSScriptRoot/build"
[void][IO.Directory]::CreateDirectory($b)
Copy-Item "$tap/fresh-context.inc" "$b/fresh-context.inc"
$entry=Get-Content "$tools/fresh.cpp" -Raw
$entry=$entry.Substring(0,$entry.IndexOf('    auto init=output(')).Replace('namespace fresh {','namespace fresh { void inspect(Models&,bank_swap::World,const fs::path&);')
$entry=$entry.Replace('if(!fs::create_directory(dir))throw std::runtime_error("Output exists");','fs::create_directories(dir);')
$entry+"inspect(m,w,dir);return 0;} }`n"+(Get-Content "$PSScriptRoot/experiment.inc" -Raw) | Set-Content "$b/probe.cpp"
(Get-Content "$tap/flags.rsp") -replace '^trace.cpp$','probe.cpp' -replace '^/Fe:trace.exe$','/Fe:probe.exe' | Set-Content -Encoding ascii "$b/flags.rsp"
$vc=[Environment]::GetFolderPath('ProgramFilesX86')+'/Microsoft Visual Studio/2022/BuildTools/VC/Auxiliary/Build/vcvars64.bat'
Push-Location $b
try { & cmd /d /c ('call "'+$vc+'" >nul && cl @flags.rsp'); if($LASTEXITCODE){throw 'Build failed'} }finally{Pop-Location}

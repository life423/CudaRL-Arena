$ErrorActionPreference='Stop'
$root=(Resolve-Path "$PSScriptRoot/../../..").Path
$original="$root/build/flexible-tail/forecast-ablation-v1"
if (!(Test-Path "$original/replay.cpp")) { & "$PSScriptRoot/build.ps1" }
$build="$root/build/flexible-tail/forecast-fresh-v1"
[void][IO.Directory]::CreateDirectory($build)
$source=Get-Content "$original/replay.cpp" -Raw
$entry='int main(int argc,char** argv){try{return ablation::run'
if($source.LastIndexOf($entry) -lt 0){throw 'Unexpected ablation entry point'}
$source.Substring(0,$source.LastIndexOf($entry)) | Set-Content "$build/fresh-context.inc"
Copy-Item -LiteralPath "$PSScriptRoot/fresh.cpp" -Destination "$build/fresh.cpp"
$flags=(Get-Content "$original/flags.rsp") -replace '^replay.cpp$','fresh.cpp' -replace '^/Fe:replay.exe$','/Fe:fresh.exe'
$flags | Set-Content -Encoding ascii "$build/flags.rsp"
$vc=[Environment]::GetFolderPath('ProgramFilesX86')+'/Microsoft Visual Studio/2022/BuildTools/VC/Auxiliary/Build/vcvars64.bat'
Push-Location $build
try { & cmd /d /c ('call "'+$vc+'" >nul && cl @flags.rsp'); if($LASTEXITCODE){throw 'Build failed'} } finally {Pop-Location}

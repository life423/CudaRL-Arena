$ErrorActionPreference='Stop'
$b="$PSScriptRoot/build"
$old="$PSScriptRoot/../build"
[void][IO.Directory]::CreateDirectory($b)
Copy-Item "$old/fresh-context.inc" "$b/fresh-context.inc"
$s=Get-Content "$old/probe.cpp" -Raw
$i=$s.IndexOf('void inspect(Models& m,World w,const fs::path& dir){')
if($i -lt 0){throw 'Missing verified fork procedure'}
($s.Substring(0,$i)+(Get-Content "$PSScriptRoot/horizon.inc" -Raw)) | Set-Content "$b/horizon.cpp"
(Get-Content "$old/flags.rsp") -replace '^probe.cpp$','horizon.cpp' -replace '^/Fe:probe.exe$','/Fe:horizon.exe' | Set-Content -Encoding ascii "$b/flags.rsp"
$vc=[Environment]::GetFolderPath('ProgramFilesX86')+'/Microsoft Visual Studio/2022/BuildTools/VC/Auxiliary/Build/vcvars64.bat'
Push-Location $b
try { & cmd /d /c ('call "'+$vc+'" >nul && cl @flags.rsp'); if($LASTEXITCODE){throw 'Build failed'} }finally{Pop-Location}


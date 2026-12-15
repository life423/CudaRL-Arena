$ErrorActionPreference='Stop'
$b="$PSScriptRoot/build"
$old="$PSScriptRoot/../decision-horizon/build"
[void][IO.Directory]::CreateDirectory($b)
Copy-Item "$old/fresh-context.inc" "$b/fresh-context.inc"
$s=Get-Content "$old/horizon.cpp" -Raw
$i=$s.IndexOf('void inspect(Models& m,World w,const fs::path& dir){')
if($i -lt 0){throw 'Missing verified fork procedure'}
($s.Substring(0,$i)+(Get-Content "$PSScriptRoot/drive.inc" -Raw)) | Set-Content "$b/drive.cpp"
(Get-Content "$old/flags.rsp") -replace '^horizon.cpp$','drive.cpp' -replace '^/Fe:horizon.exe$','/Fe:drive.exe' | Set-Content -Encoding ascii "$b/flags.rsp"
$vc=[Environment]::GetFolderPath('ProgramFilesX86')+'/Microsoft Visual Studio/2022/BuildTools/VC/Auxiliary/Build/vcvars64.bat'
Push-Location $b
try { & cmd /d /c ('call "'+$vc+'" >nul && cl @flags.rsp'); if($LASTEXITCODE){throw 'Build failed'} }finally{Pop-Location}



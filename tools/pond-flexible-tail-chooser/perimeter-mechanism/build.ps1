# Build a private, instrumented copy from the exact native Release evaluator configuration.
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path "$PSScriptRoot/../../..").Path
$src = "$root/tools/pond-flexible-tail-chooser"
$b = "$root/build/flexible-tail/perimeter-mechanism-v1"
[void][IO.Directory]::CreateDirectory("$b/rl")
$native = "$root/build/flexible-tail/temperature-v1/native"
[xml]$proj = Get-Content "$native/request_bank_swap_audit.vcxproj" -Raw
$config = $proj.Project.ItemDefinitionGroup | Where-Object Condition -like "*'Release|x64'*"
$header = Get-Content "$root/src/rl/flexible_tail_dual_forecast.h" -Raw
$needle = 'if(estimate<minimum){minimum=estimate;'
if ($header.IndexOf($needle) -lt 0) { throw 'Forecast tap unavailable' }
$probe = 'if (tap.active && tap.action==a && tap.pulse==pulse) { tap.point[step]={com,endpoint_angle,v,estimate,clearance_at(com,endpoint_angle)}; if(estimate<minimum)tap.selected=step; }'
$decl = 'struct TapPoint { physics::V com; float theta,speed,map,qualified; }; struct Tap {bool active=false; int action,pulse,selected=-1; TapPoint point[30];}; inline thread_local Tap tap{};'
$header.Replace('struct Pair {', "$decl struct Pair {").Replace($needle,"$probe $needle") | Set-Content "$b/rl/flexible_tail_dual_forecast.h"
$base = (Get-Content "$src/request-bank-swap-audit.cpp" -Raw).Replace('int main(int argc,char** argv)','int archived_main(int argc,char** argv)')
$base + [Environment]::NewLine + (Get-Content "$PSScriptRoot/replay.cpp.inc" -Raw) | Set-Content "$b/replay.cpp"
$defs = (([string]$config.ClCompile.PreprocessorDefinitions) -split ';' | Where-Object { $_ -and $_ -notlike '%*' } | ForEach-Object { '/D' + $_.Replace('"','\"') })
if ($defs -notcontains '/DCUDARL_DUAL_FORECAST=1') {throw 'Missing build definitions'}
$vc = [Environment]::GetFolderPath('ProgramFilesX86')+'/Microsoft Visual Studio/2022/BuildTools/VC/Auxiliary/Build/vcvars64.bat'
$flags = @('/nologo','/O2','/Ob2','/MD','/EHsc','/std:c++17',('/I"'+$b+'"'),('/I"'+$src+'"'),('/I"'+$root+'/src"'),('/I"'+$root+'/src/nn"'),('/I"'+$native+'"')) + $defs + @('replay.cpp',('"'+$root+'/src/core/checkpoint.cpp"'),'/Fe:replay.exe')
$flags | Set-Content -Encoding ascii "$b/flags.rsp"
Push-Location $b
try { & cmd /d /c ('call "'+$vc+'" >nul && cl @flags.rsp'); if ($LASTEXITCODE) {throw 'Native diagnostic build failed'} } finally {Pop-Location}


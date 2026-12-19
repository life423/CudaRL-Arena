# Derive the host tool from the native Release configuration, with a private header.
$ErrorActionPreference='Stop'
$root=(Resolve-Path "$PSScriptRoot/../../..").Path
$src="$root/tools/pond-flexible-tail-chooser"
$b="$root/build/flexible-tail/forecast-ablation-v1"
[void][IO.Directory]::CreateDirectory("$b/rl")
$native="$root/build/flexible-tail/temperature-v1/native"
[xml]$proj=Get-Content "$native/request_bank_swap_audit.vcxproj" -Raw
$config=$proj.Project.ItemDefinitionGroup | Where-Object Condition -like "*'Release|x64'*"
$script:header=Get-Content "$root/src/rl/flexible_tail_dual_forecast.h" -Raw
function Patch-PrivateCopy($old,$new) {
    if($script:header.IndexOf($old) -lt 0){throw "Missing insertion point $old"}
    $script:header=$script:header.Replace($old,$new)
}
Patch-PrivateCopy 'struct Pair {' ((Get-Content "$PSScriptRoot/response.h.inc" -Raw)+"`nstruct Pair {")
Patch-PrivateCopy 'const auto r=maneuver_room::response(a);' 'if(trial.active && a!=trial.action)continue; const auto r=maneuver_room::response(a);'
Patch-PrivateCopy 'float minimum=initial;' 'if(trial.active && pulse!=trial.pulse)continue; TrialResponse response; if(trial.active)response.start(w,dir,omega,held_error,a); float minimum=initial;'
Patch-PrivateCopy 'const float t=(step+.5f)*dt,theta=angle(t);' 'const float t=(step+.5f)*dt;float theta=angle(t),course=angle((step+1)*dt),body_angle=course; if(trial.active && trial.model)response.step(step,release,r,rel,angle,theta,course,body_angle);'
Patch-PrivateCopy 'const float endpoint_angle=angle((step+1)*dt),estimate=gap(com,endpoint_angle);' 'const float endpoint_angle=body_angle,estimate=gap(com,endpoint_angle); if(trial.active)trial.points[step]={com,course,body_angle};'
$header | Set-Content "$b/rl/flexible_tail_dual_forecast.h"
$base=(Get-Content "$src/request-bank-swap-audit.cpp" -Raw).Replace('int main(int argc,char** argv)','int archived_main(int argc,char** argv)')
$base+[Environment]::NewLine+(Get-Content "$PSScriptRoot/replay.cpp.inc" -Raw) | Set-Content "$b/replay.cpp"
$defs=(([string]$config.ClCompile.PreprocessorDefinitions) -split ';' | Where-Object {$_ -and $_ -notlike '%*'} | ForEach-Object {'/D'+$_.Replace('"','\"')})
if($defs -notcontains '/DCUDARL_DUAL_FORECAST=1'){throw 'Missing build definitions'}
$vc=[Environment]::GetFolderPath('ProgramFilesX86')+'/Microsoft Visual Studio/2022/BuildTools/VC/Auxiliary/Build/vcvars64.bat'
$flags=@('/nologo','/O2','/Ob2','/MD','/EHsc','/std:c++17',('/I"'+$b+'"'),('/I"'+$src+'"'),('/I"'+$root+'/src"'),('/I"'+$root+'/src/nn"'),('/I"'+$native+'"'))+$defs+@('replay.cpp',('"'+$root+'/src/core/checkpoint.cpp"'),'/Fe:replay.exe')
$flags | Set-Content -Encoding ascii "$b/flags.rsp"
Push-Location $b
try { & cmd /d /c ('call "'+$vc+'" >nul && cl @flags.rsp'); if($LASTEXITCODE){throw 'Build failed'} } finally {Pop-Location}

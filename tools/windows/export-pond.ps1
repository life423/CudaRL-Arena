#requires -Version 7.3
# From an x64 VS developer shell. Default operation is read-only input validation.
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$Source,
    [Parameter(Mandatory)][string]$Receipt,
    [switch]$Export,
    [string]$Godot,
    [string]$Bindings,
    [string]$Template,
    [string]$Notices,
    [string]$Output
)
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
$env:GIT_OPTIONAL_LOCKS = '0'
$Source = (Resolve-Path -LiteralPath $Source).Path
$Receipt = (Resolve-Path -LiteralPath $Receipt).Path
$prepare = Join-Path $PSScriptRoot 'prepare-pond.mjs'
node $prepare $Source $Receipt --check
if (!$Export) { return }

# Use a clean, dedicated application checkout and an empty, unique build directory.
if (!(Get-Item -LiteralPath $Source -Force).PSIsContainer -or
    (git -C $Source status --porcelain --untracked-files=normal)) { throw 'Expected a clean application checkout' }
$Bindings = (Resolve-Path -LiteralPath $Bindings).Path
$Notices = (Resolve-Path -LiteralPath $Notices).Path
$Godot = (Resolve-Path -LiteralPath $Godot).Path
if ((& $Godot --version) -notmatch '^4\.4\.1\.stable') { throw 'Use Godot 4.4.1 stable and matching templates' }
if (!$Output -or (Test-Path -LiteralPath $Output)) { throw 'Supply a new output path' }
$Output = [IO.Path]::GetFullPath($Output)
$project = Join-Path $Output 'project'
$payload = Join-Path $Output 'payload'
node $prepare $Source $Receipt $Output
$common = @('-G','Visual Studio 17 2022','-A','x64')
$targets = '75-real;80-real;86-real;89-real;90-real;120-real;120-virtual'
# Keep absolute checkout paths out of __FILE__ diagnostics. The Windows CUDA
# host compiler also honors CL. Limit this setting to the two native builds.
$previousCL = $env:CL
$prefix = Split-Path $Source -Parent
if (!$Bindings.StartsWith("$prefix\",[StringComparison]::OrdinalIgnoreCase)) {
    $prefix = $env:USERPROFILE
}
try {
    $env:CL = "$previousCL /d1trimfile:""$prefix"""
    cmake -S "$Source/tools/pond-food" -B "$Output/food" @common "-DCMAKE_CUDA_ARCHITECTURES=$targets"
    cmake --build "$Output/food" --config Release --target food_live_train
    $learner = "$payload/food_learner/food_live_train.exe"
    Copy-Item -LiteralPath "$Output/food/Release/food_live_train.exe" -Destination $learner
    $elf = (cuobjdump --list-elf $learner) -join [Environment]::NewLine
    foreach ($arch in 75,80,86,89,90,120) {
        if ($elf -notmatch "sm_$arch\b") { throw "Missing CUDA target $arch" }
    }
    if (((cuobjdump --list-ptx $learner) -join [Environment]::NewLine) -notmatch 'sm_120\b') { throw 'Missing forward PTX' }

    # CMake also copies its DLL to a path relative to the source root. Redirect that
    # staging target into the isolated export folder so it never replaces the development bridge.
    $relative = [IO.Path]::GetRelativePath($Source, $project).Replace('\','/')
    if ([IO.Path]::IsPathRooted($relative)) { throw 'Build on the same drive as the source' }
    cmake -S "$Source/tools/pond-flexible-tail-live" -B "$Output/bridge" @common `
        "-DCUDARL_GODOT_CPP_ROOT=$Bindings" "-DCUDARL_GODOT_PROJECT=$relative" `
        -DCUDARL_WHOLE_POND_COMMIT=ON -DCUDARL_WHOLE_POND_STALE=ON -DCUDARL_FOOD=ON
    cmake --build "$Output/bridge" --config Release --target stage_flexible_tail_live
} finally {
    $env:CL = $previousCL
}
$bridge = 'addons/flexible_tail_live/bin/flexible_tail_live.dll'
$exeTemplate = (Get-Item -LiteralPath $Template)
if ($exeTemplate.VersionInfo.FileVersion -ne '4.4.1') { throw 'Use the matching 4.4.1 Windows release template' }
$custom = $exeTemplate.FullName.Replace('\','/')
"custom_template/release=`"$custom`"" | Add-Content "$project/export_presets.cfg"
& $Godot --headless --path $project --import
& $Godot --headless --path $project --export-release 'Windows Desktop' "$payload/TadpolePond.exe"
if (!(Test-Path -LiteralPath "$payload/flexible_tail_live.dll")) {
    Copy-Item -LiteralPath "$project/$bridge" -Destination "$payload/flexible_tail_live.dll"
}
if ((Get-FileHash "$payload/flexible_tail_live.dll").Hash -ne (Get-FileHash "$project/$bridge").Hash) { throw 'Wrong bridge' }
Copy-Item -LiteralPath $Notices -Destination "$payload/THIRD-PARTY-NOTICES.txt"
foreach ($file in $learner,"$payload/flexible_tail_live.dll","$payload/TadpolePond.exe") {
    $dependencies = dumpbin /dependents $file
    $dependencies | Set-Content -LiteralPath "$Output/$([IO.Path]::GetFileName($file)).dependencies.txt"
    if ($dependencies -match 'cudart.*\.dll') { throw 'Unexpected dynamic CUDA runtime dependency' }
}
Write-Host 'Export staged. Review dependency reports and test the exported application before packaging.'

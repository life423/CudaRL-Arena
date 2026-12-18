# Offline only. Rebuild the four long-memory step-16 recordings without installing its actor.
# From minimal-foundation run .\tools\pond-flexible-tail-chooser\capture-watch.ps1
$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path "$PSScriptRoot/../..").Path
$study = Join-Path $repo 'assets/research-evidence/pond-flexible-tail-long-memory-v1'
$recordings = Join-Path $repo 'flexible-tail-preview/recordings'
$receipt = Get-Content "$study/continuous.receipt.json" -Raw | ConvertFrom-Json
$names = 'godot_rest','northeast','west','southwest'
if ($receipt.step -ne 16 -or $receipt.inputs.Count -ne 5 -or ![BitConverter]::IsLittleEndian) {
    throw 'Expected step-16 inputs on a little-endian host.'
}
$work = New-Item -ItemType Directory -Path "$repo/build/flexible-tail/watch-v1/$([guid]::NewGuid().ToString('N'))"
$inputs = foreach ($item in $receipt.inputs[1..4]) {
    $file = Join-Path $repo $item.file
    if ((Get-FileHash -LiteralPath $file).Hash -ne $item.sha256) { throw "Changed input $file" }
    $file
}
$habitat = Get-Content "$repo/flexible-tail-preview/habitat.json" -Raw | ConvertFrom-Json
$header = Get-Content "$PSScriptRoot/../pond-flexible-tail-check/habitat_config.h.in" -Raw
foreach ($key in 'water_radius_x_m','water_radius_z_m','flat_radius_x_m','flat_radius_z_m','floor_y_m','reference_scale_m') {
    $header = $header.Replace("@$key@", $habitat.$key.ToString('G17',[Globalization.CultureInfo]::InvariantCulture))
}
[IO.File]::WriteAllText("$work/habitat_config.h",$header)

# Instrument only the local build copy. Duplicate decision/pass rows are excluded.
$source = Get-Content "$PSScriptRoot/rate-evaluate.cpp" -Raw
function Add-PoseCapture([string]$key,[string]$code) {
    if ([regex]::Matches($script:source,[regex]::Escape($key)).Count -ne 1) { throw "Expected a unique $key" }
    $script:source = $script:source.Replace($key,$key+[Environment]::NewLine+$code)
}
Add-PoseCapture 'Case row{start, horizon_s};' @'
    std::ofstream frames(output / (std::string(start.name) + ".bin"), std::ios::binary);
    frames.exceptions(std::ios::badbit | std::ios::failbit);
    int frame_count = 0;
'@
Add-PoseCapture 'const auto log = [&](const char* event, int action = -1, const float* logits = nullptr) {' @'
        if (std::strcmp(event,"start")==0 || std::strcmp(event,"macro")==0) {
            static_assert(tail::stations==6 && sizeof(float)==4);
            if(row.complete_controls != frame_count*4) throw std::runtime_error("Wrong sample cadence");
            const auto& body = world.motor.navigation.motion.body;
            const auto& q = body.orientation;
            // xyz metres, xyzw orientation, seven xyz spine stations, COM xyz, rolling mm/s.
            std::array<float,32> values{};
            int k=0;
            const auto xyz=[&](V p){values[k++]=p.x; values[k++]=p.y; values[k++]=p.z;};
            xyz(body.position*physics::scale);
            values[k++]=q.x; values[k++]=q.y; values[k++]=q.z; values[k++]=q.w;
            for (const auto& p:world.pose.spine_m) xyz(p);
            xyz(world.pose.com_m);
            values[k++]=1000.f*speed();
            if (k!=32 || !std::all_of(values.begin(),values.end(),[](float x){return std::isfinite(x);}))
                throw std::runtime_error("Invalid pose");
            frames.write(reinterpret_cast<const char*>(values.data()),sizeof(float)*values.size());
            ++frame_count;
        }
'@
[IO.File]::WriteAllText("$work/watch.cpp",$source)
$defines = '/DCUDARL_SPLIT_EVAL=1 /DCUDARL_RELIABLE_CHOOSER=1 /DCUDARL_APPENDED_COVERAGE=1 /DCUDARL_MANEUVER_ROOM=1 /DCUDARL_SHORE_PRACTICE=1 /DCUDARL_DUAL_FORECAST=1 /DCUDARL_LOCAL_WET_CLEARANCE=1 /DCUDARL_LOCAL_CAPSULE_FOOTPRINT=1 /DCUDARL_CERTIFY_CAPSULE=1 /DCUDARL_THREE_DEPTHS=1'
$vs = & "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (!$vs) { throw 'Visual Studio C++ tools required.' }
Push-Location $work
try {
    & cmd.exe /d /c "call ""$vs\Common7\Tools\VsDevCmd.bat"" -arch=x64 -no_logo && cl /nologo /std:c++17 /EHsc /O2 /MD /DNDEBUG /fp:precise $defines /I../../../../src /I../../../../src/nn /I../../../../tools/pond-flexible-tail-chooser watch.cpp ../../../../src/core/checkpoint.cpp"
    if ($LASTEXITCODE) { throw 'Capture build failed.' }
} finally { Pop-Location }

$target = "$work/replay"
& "$work/watch.exe" @inputs $target 0 --continuous-coverage
# Exit 1 is the recorded coverage failure. No qualification gate is being waived.
if ($LASTEXITCODE -ne $receipt.exit) { throw 'Unexpected evaluator result.' }
$summary = Get-Content "$target/summary.json" -Raw | ConvertFrom-Json
if ($summary.physical_passes -ne 4 -or $summary.resets -ne 0 -or $summary.optimizer_updates -ne 0) { throw 'Invalid replay.' }
foreach ($name in $names) {
    $trace = "traces/endurance_$name.csv"
    if ((Get-FileHash "$study/continuous/$trace").Hash -ne (Get-FileHash "$target/$trace").Hash) {
        throw "Replay drifted from recorded trajectory $name"
    }
    $capture = "$target/endurance_$name.bin"
    $dest = "$recordings/$name.bin"
    if ((Get-Item $capture).Length -ne 22501*32*4) { throw "Incomplete recording $name" }
    if ((Test-Path $dest) -and (Get-FileHash $dest).Hash -ne (Get-FileHash $capture).Hash) {
        throw "Refusing to overwrite different recording $dest"
    }
}
foreach ($name in $names) {
    $dest = "$recordings/$name.bin"
    if (!(Test-Path $dest)) { [IO.File]::Copy("$target/endurance_$name.bin",$dest) }
    Write-Output "$name 22501 frames, trace matched, SHA-256 $((Get-FileHash $dest).Hash)"
}
exit 0

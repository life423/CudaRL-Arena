# Run from the repository root. Emscripten 4.0.10, independent of Windows packaging.
param([string]$Compiler='em++')
$ErrorActionPreference='Stop'
$PSNativeCommandUseErrorActionPreference=$true
$out='build/pond-browser'
New-Item -ItemType Directory -Path $out -Force | Out-Null
$config=Get-Content tools/pond-flexible-tail-check/habitat_config.h.in -Raw
$pond=Get-Content flexible-tail-preview/habitat.json -Raw | ConvertFrom-Json
foreach ($item in $pond.PSObject.Properties) {
    $config=$config.Replace("@$($item.Name)@",[string]$item.Value)
}
if ($config.Contains('@')) { throw 'Unmapped pond parameter' }
$config | Set-Content "$out/habitat_config.h" -Encoding ascii
$swim='tools/pond-whole-pond/godot-preview/live_data'
$base='flexible-tail-preview/live_data'
$flags=@('RELIABLE_CHOOSER','APPENDED_COVERAGE','WHOLE_POND','LOCAL_WET_CLEARANCE',
    'LOCAL_CAPSULE_FOOTPRINT','CERTIFY_CAPSULE','WHOLE_POND_COMMIT','WHOLE_POND_STALE') |
    ForEach-Object { "-DCUDARL_$_=1" }
& $Compiler tools/pond-browser/swim.cpp src/core/checkpoint.cpp -Isrc -Isrc/nn "-I$out" @flags `
    -std=c++17 -O3 -ffp-contract=off --no-entry -sMODULARIZE=1 -sEXPORT_NAME=Swimmer `
    -sENVIRONMENT=worker -sEXPORTED_RUNTIME_METHODS=HEAPF32 -sSTACK_SIZE=1048576 -sINITIAL_MEMORY=8388608 -sALLOW_MEMORY_GROWTH=0 `
    --embed-file "$swim/preview-chooser-crossing-cp2-3320.bin@/chooser" `
    --embed-file "$swim/preview-motor-heading-h2-128.bin@/motor" `
    --embed-file "$base/fitted-gait.bin@/gait" --embed-file "$base/straight-evaluation-starts.bin@/starts" `
    -o "$out/swim.js"

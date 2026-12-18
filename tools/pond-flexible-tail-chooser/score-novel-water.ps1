# Run from the minimal-foundation root. The first score caches 2,134 selected
# decision observations from the old frozen replay. Later scores reuse the cache.
param([string]$Candidate,[string]$Output,[switch]$BuildOnly)
$ErrorActionPreference='Stop'
$root=(Resolve-Path "$PSScriptRoot/../..").Path
Push-Location $root
try{
    $build='build/flexible-tail/novel-water-forks-v1'
    $native='build/flexible-tail/long-memory-v1/native'
    $source='assets/research-evidence/pond-flexible-tail-long-memory-v1/data'
    $trainer="$source/training"
    $gait='flexible-tail-preview/live_data/fitted-gait.bin'
    $motor='flexible-tail-preview/live_data/exploration-motor-88.bin'
    $exe="$build/score.exe"
    $cache="$build/observations.bin"
    if(!(Test-Path "$build/kernels.obj") -or !(Test-Path "$native/habitat_config.h")){
        throw 'Expected existing run-novel-water-forks native build'
    }
    if($BuildOnly -or !(Test-Path $exe)){
        $vs=Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\2022\BuildTools\Common7\Tools\VsDevCmd.bat'
        $flags='-DCUDARL_RELIABLE_CHOOSER=1 -DCUDARL_APPENDED_COVERAGE=1 -DCUDARL_MANEUVER_ROOM=1 -DCUDARL_SHORE_PRACTICE=1 -DCUDARL_DUAL_FORECAST=1 -DCUDARL_LOCAL_WET_CLEARANCE=1 -DCUDARL_LOCAL_CAPSULE_FOOTPRINT=1 -DCUDARL_CERTIFY_CAPSULE=1 -DCUDARL_THREE_DEPTHS=1 -DCUDARL_COVERAGE_CHOOSER=1 -DCUDARL_REGION_CREDIT=1 -I../../../src -I../../../src/nn -I../long-memory-v1/native'
        Push-Location $build
        try {
            & cmd.exe /d /c "call ""$vs"" -arch=x64 -no_logo && cl /nologo /std:c++17 /O2 /MT /EHsc /fp:precise $flags ../../../tools/pond-flexible-tail-chooser/score-novel-water.cpp checkpoint.obj kernels.obj /Fe:score.exe /link /libpath:""%CUDA_PATH%\lib\x64"" cudart_static.lib"
            if($LASTEXITCODE){throw 'Score executable build failed'}
        }finally{Pop-Location}
    }
    if($BuildOnly){return}
    if(!$Candidate -or !$Output -or (Test-Path $Output)){throw 'Specify -Candidate <actor.bin> -Output <new folder>'}
    $pins=(Get-Content "$source/bindings.json" -Raw | ConvertFrom-Json).pins
    foreach($p in $pins){
        if(($p.file -match 'live_data[\\/](fitted-gait|exploration-motor-88)\.bin|optimizer-2\.bin|split-chooser\.h') -and
              (Get-FileHash -LiteralPath $p.file).Hash -ne $p.sha256){throw $p.file}
    }
    foreach($p in (Get-Content "$source/result.json" -Raw | ConvertFrom-Json).hashes){
        if((Get-FileHash -LiteralPath "$trainer/$($p.file)").Hash -ne $p.sha256){throw $p.file}
    }
    $cached=Test-Path $cache
    $start=Get-Date
    $candidateHash=(Get-FileHash -LiteralPath $Candidate).Hash
    & $exe $gait $motor $trainer $cache $Candidate $Output
    if($LASTEXITCODE){throw 'Native scoring failed'}
    if($candidateHash -ne (Get-FileHash -LiteralPath $Candidate).Hash){throw 'Candidate changed during replay'}
    & node tools/pond-flexible-tail-qualification/score-novel-water.mjs $Output
    if($LASTEXITCODE){throw 'Outcome alignment failed'}
    [ordered]@{candidate=$Candidate;sha256=$candidateHash;motor=(Get-FileHash $motor).Hash;cached=$cached;
         observations=(Get-FileHash $cache).Hash;exe=(Get-FileHash $exe).Hash;optimizer_steps=0;
         elapsed_s=((Get-Date)-$start).TotalSeconds} | ConvertTo-Json | Set-Content "$Output/receipt.json"
}finally{Pop-Location}

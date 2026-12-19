# Standalone frozen replay. No trainer build, PPO updates or packaging.
$ErrorActionPreference='Stop'
$repo=(Resolve-Path "$PSScriptRoot/../..").Path
Push-Location $repo
try{
    $build='build/flexible-tail/novel-water-forks-v1'
    $p='assets/research-evidence/pond-flexible-tail-long-memory-v1/data'
    $s='assets/research-evidence/pond-flexible-tail-novel-water-forks-v1'
    $binding=Get-Content "$p/bindings.json" -Raw|ConvertFrom-Json
    $result=Get-Content "$p/result.json" -Raw|ConvertFrom-Json
    function Confirm-ReplayInputs {
        foreach($row in $result.hashes){
            if((Get-FileHash -LiteralPath "$p/training/$($row.file)").Hash -ne $row.sha256){throw $row.file}
        }
        foreach($row in $binding.pins){
            if(($row.file -match 'live_data|optimizer-2|train\.cu|straight-credit\.cuh|split-chooser\.h') -and
               (Get-FileHash -LiteralPath $row.file).Hash -ne $row.sha256){throw $row.file}
        }
    }
    Confirm-ReplayInputs
    # Configure only to regenerate the pond header on a fresh checkout.
    $header='build/flexible-tail/long-memory-v1/native'
    if(!(Test-Path "$header/habitat_config.h")){
        $header="$build/native"
        & cmake -S $PSScriptRoot -B $header
        if($LASTEXITCODE){throw 'Cannot configure habitat'}
    }
    $vs=Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\2022\BuildTools\Common7\Tools\VsDevCmd.bat'
    $flags='-DCUDARL_RELIABLE_CHOOSER=1 -DCUDARL_APPENDED_COVERAGE=1 -DCUDARL_MANEUVER_ROOM=1 -DCUDARL_SHORE_PRACTICE=1 -DCUDARL_DUAL_FORECAST=1 -DCUDARL_LOCAL_WET_CLEARANCE=1 -DCUDARL_LOCAL_CAPSULE_FOOTPRINT=1 -DCUDARL_CERTIFY_CAPSULE=1 -DCUDARL_THREE_DEPTHS=1 -DCUDARL_COVERAGE_CHOOSER=1 -DCUDARL_REGION_CREDIT=1 -I../../../src -I../../../src/nn'
    $include=(Resolve-Path $header).Path
    $src='../../../tools/pond-flexible-tail-chooser/novel-water-forks'
    New-Item -ItemType Directory -Force $build|Out-Null
    Push-Location $build
    try{
        $init="call ""$vs"" -arch=x64 -no_logo"
        & cmd.exe /d /c "$init && nvcc --std=c++17 -O3 --fmad=false -arch=sm_120 -Xcompiler ""/MT /EHsc /fp:precise"" $flags -I""$include"" -c $src.cu -o kernels.obj"
        if($LASTEXITCODE){throw 'CUDA build failed'}
        & cmd.exe /d /c "$init && cl /nologo /std:c++17 /O2 /MT /EHsc /fp:precise $flags -I""$include"" $src.cpp ../../../src/core/checkpoint.cpp kernels.obj /Fe:forks.exe /link /libpath:""%CUDA_PATH%\lib\x64"" cudart_static.lib"
        if($LASTEXITCODE){throw 'Host build failed'}
    }finally{Pop-Location}
    New-Item -ItemType Directory -Path $s -Force|Out-Null
    $name='readout'
    if(Test-Path "$s/readout"){$name='diagnostic-'+[guid]::NewGuid().ToString("N").Substring(0,6)}
    $start=Get-Date
    & "$build/forks.exe" flexible-tail-preview/live_data/fitted-gait.bin flexible-tail-preview/live_data/exploration-motor-88.bin $p "$s/$name"
    $code=$LASTEXITCODE
    $secs=((Get-Date)-$start).TotalSeconds
    Confirm-ReplayInputs
    [ordered]@{exit=$code;elapsed_s=$secs;optimizer_steps=0;inputs_verified=$true;exe=(Get-FileHash "$build/forks.exe").Hash} |
        ConvertTo-Json | Set-Content "$s/$name.receipt.json"
    if($code){throw "Replay failed with $code"}
    & node tools/pond-flexible-tail-qualification/novel-water-forks.mjs $name
    if($LASTEXITCODE){throw 'Readout checks failed'}
    Write-Output "$s/$name"
}finally{Pop-Location}

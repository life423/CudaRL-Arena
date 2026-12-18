# PowerShell 7. Only the CPU decoder_map_v2 build can be used here.
param([switch]$DecoderStallMapV2)
$ErrorActionPreference='Stop'
if (!$DecoderStallMapV2){throw 'Explicit -DecoderStallMapV2 required'}
Push-Location (Resolve-Path "$PSScriptRoot/../../..")
try {
    $dir='tools/pond-flexible-tail-decoder-map/v2'
    $build='build/flexible-tail/decoder-stall-map-v2/native'
    $out='assets/research-evidence/pond-flexible-tail-decoder-stall-map-v2'
    if (Test-Path -LiteralPath $out){throw 'This version is already reserved. No retry or overwrite.'}
    $exe="$build/harness/Release/decoder_map_v2.exe"
    $header="$build/private/rl/flexible_tail_fast_steering.h"
    $pins=[ordered]@{
        "$dir/protocol.json"='2F5C77DB4792815758111BB6B459E976611CC5C08EA226D53E53569BED771741'
        "$header"='7DB6B9C2FDC6A0B131C27C437A674FDE8F126ED64C84C68C81C2B59E74E71DB4'
        "$dir/../report.ps1"='58E2C746C92FD9448599EF3BF21C8F25FD2879190BB717125FDEDA39C58A7A85'
    }
    $ref=(Get-Content -Raw "$dir/protocol.json"|ConvertFrom-Json).reference
    $base=$ref.study
    $pins["$base/cases.csv"]=$ref.sha256_cases
    $pins["$base/analysis/manifest.csv"]=$ref.sha256_manifest
    $pins["$base/protocol.json"]=$ref.sha256_protocol
    foreach($item in 'before','after'){$pins["$base/$item.csv"]=$ref.sha256_before_after}
    function Assert-Matches($map) {
        foreach ($item in $map.GetEnumerator()){
            if ((Get-FileHash -LiteralPath $item.Key -Algorithm SHA256).Hash -ne $item.Value){throw "Changed input: $($item.Key)"}
        }
    }
    Assert-Matches $pins
    $previous=Import-Csv "$base/before.csv"
    $paths=@($previous.path)[0..5]
    foreach($entry in $previous){$pins[$entry.path]=$entry.sha256}
    foreach($entry in (Import-Csv "$base/analysis/manifest.csv")){$pins["$base/$($entry.file)"]=$entry.sha256}
    foreach($file in $exe,"$dir/CMakeLists.txt","$dir/run.ps1","$dir/compare.ps1"){
        $pins[$file]=(Get-FileHash $file).Hash
    }
    function Get-StudySnapshot {
        foreach($file in $pins.Keys){[pscustomobject]@{path=$file;sha256=(Get-FileHash -LiteralPath $file).Hash}}
    }
    $before=@(Get-StudySnapshot)
    foreach ($row in $before){if($row.sha256 -ne $pins[$row.path]){throw "Unexpected input $($row.path)"}}
    $null=New-Item -Type Directory -Path $out
    Copy-Item "$dir/protocol.json" "$out/protocol.json"
    $before | Export-Csv "$out/before.csv" -NoTypeInformation
    $success=$false
    $all=[Collections.Generic.List[object]]::new()
    $stages=[Collections.Generic.List[object]]::new()
    $clock=[Diagnostics.Stopwatch]::StartNew()
    try {
        foreach ($stage in (@('twins')+@(0..11))){
            $name=if($stage -eq 'twins'){'twins'}else{'batch-{0:d2}' -f $stage}
            # The fixed v1 case driver is reused byte for byte with the private v2 decoder.
            $argv=@('--decoder-stall-map-v1',"$stage")+$paths+@("$out/$name")
            $sw=[Diagnostics.Stopwatch]::StartNew()
            $p=Start-Process -FilePath $exe -WorkingDirectory (Get-Location).Path -ArgumentList $argv -PassThru -WindowStyle Hidden -RedirectStandardOutput "$out/$name.stdout" -RedirectStandardError "$out/$name.stderr"
            $ended=$p.WaitForExit([Math]::Max(1,[int](20000-$sw.ElapsedMilliseconds)))
            if (!$ended){$p.Kill();$p.WaitForExit()}
            $seconds=$sw.Elapsed.TotalSeconds
            $stages.Add([pscustomobject]@{stage=$name;seconds=$seconds;exit_code=$p.ExitCode;timeout=(!$ended -or $seconds -gt 20)})
            $stages | Export-Csv "$out/stages.csv" -NoTypeInformation
            if (!$ended -or $seconds -gt 20 -or $p.ExitCode -ne 0){throw "Stopped in $name. $(Get-Content "$out/$name.stderr" -Raw)"}
            if ($stage -eq 'twins'){
                foreach($file in 'twins','starts'){
                    if ((Get-FileHash "$out/twins/$file.csv").Hash -ne (Get-FileHash "$base/twins/$file.csv").Hash){
                        throw "Preflight $file changed"
                    }
                }
                $pairs=@(Import-Csv "$out/twins/twins.csv")
                if($pairs.Count -ne 8 -or @($pairs|Where-Object pass -ne 1).Count){throw 'Physics gate failed'}
                (Get-FileHash "$out/twins/twins.csv").Hash | Set-Content "$out/twins/qualified"
            }else{
                $rows=@(Import-Csv "$out/$name/cases.csv")
                if($rows.Count -ne 88 -or @($rows|Where-Object {$_.fault -ne '0' -or $_.accepted -ne '4800' -or $_.attempted -ne '4800'}).Count){throw 'Physical gate failed'}
                foreach($row in $rows){$all.Add($row)}
            }
            Write-Output ("{0}: {1:N3} s, {2} trials" -f $name,$seconds,$all.Count)
        }
        if($all.Count -ne 1056 -or (Compare-Object (0..1055) @($all|ForEach-Object {[int]$_.id}))){throw 'Wrong trial set'}
        $all | Sort-Object {[int]$_.id} | Export-Csv "$out/cases.csv" -NoTypeInformation
        $success=$true
    }finally{
        $elapsed=$clock.Elapsed.TotalSeconds
        $after=@(Get-StudySnapshot)
        $after | Export-Csv "$out/after.csv" -NoTypeInformation
        $ok=!(Compare-Object $before $after -Property path,sha256)
        [ordered]@{study='decoder-stall-map-v2';backend='C++ CPU';utc=[DateTime]::UtcNow.ToString('o')
            diagnostic_input_substitution=$true;completed=($success -and $ok);unchanged_hashes=$ok
            wall_seconds=$elapsed;completed_batches_trials=$all.Count;ppo_updates=0;optimizer_steps=0
        } | ConvertTo-Json | Set-Content "$out/receipt.json"
        if(!$ok){throw 'Hash changes during study'}
    }
    & "$dir/../report.ps1" -Evidence $out
    & "$dir/compare.ps1" -Evidence $out
} finally {Pop-Location}

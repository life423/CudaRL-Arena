#requires -Version 7.4
# Fresh, local, per-test directories only. No desktop interaction or registry changes.
param(
    [Parameter(Mandatory)][string]$Setup,
    [Parameter(Mandatory)][string]$TestRoot,
    [Parameter(Mandatory)][ValidateSet('install','capture','nocuda','learn','restore','reinstall','check')][string]$Action
)
$ErrorActionPreference='Stop'
$Setup=(Resolve-Path -LiteralPath $Setup).Path
$root=[IO.Path]::GetFullPath($TestRoot)
$dir=Join-Path $root 'Installed Pond'
$exe=Join-Path $dir 'TadpolePond.exe'
$profilePath=Join-Path $root 'Profile'
$learning=Join-Path $profilePath 'CudaRL/Tadpole Pond/learning/cp2-3320-s5-f4'
$run=Join-Path $learning 'run'
if ($Action -eq 'install') {
    if (Test-Path -LiteralPath $root) { throw 'Use a new test directory' }
    New-Item -ItemType Directory -Path $profilePath | Out-Null
    (Get-FileHash -LiteralPath $Setup).Hash | Set-Content "$root/setup.sha256"
}
if ((Get-Content "$root/setup.sha256") -ne (Get-FileHash $Setup).Hash) { throw 'Not the same installer' }
if ($Action -in 'install','reinstall') {
    if ($Action -eq 'reinstall') {
        $before=(Get-FileHash "$run/state.bin").Hash
        if ($before -ne (Get-Content "$root/save.sha256")) { throw 'Unexpected pre-upgrade save' }
    }
    $process=Start-Process -FilePath $Setup -ArgumentList "/S /D=$dir" -WindowStyle Hidden -Wait -PassThru
    if ($process.ExitCode -or !(Test-Path $exe)) {throw "Installer failed $($process.ExitCode)"}
    $payload=Join-Path (Split-Path (Split-Path $Setup)) 'payload'
    foreach($file in Get-ChildItem $payload -File -Recurse) {
        $rel=[IO.Path]::GetRelativePath($payload,$file.FullName)
        if ((Get-FileHash $file.FullName).Hash -ne (Get-FileHash (Join-Path $dir $rel)).Hash) {throw "Mismatch $rel"}
    }
    if ($Action -eq 'reinstall' -and (Get-FileHash "$run/state.bin").Hash -ne $before) { throw 'Lost learning' }
    Write-Host "PASS $Action"
    return
}
if ($Action -eq 'check') {
    Get-ChildItem $root -Filter '*.log' | Select-String -Pattern 'PASS|FAILED|ERROR|Initial policy|Restored policy'
    return
}
$environment=@{POND_TEST=$Action; POND_OUTPUT=$root; APPDATA=$profilePath}

if ($Action -eq 'nocuda') { $environment.CUDA_VISIBLE_DEVICES='-1' }
if ($Action -eq 'restore') { $environment.POND_HASH=(Get-Content "$root/save.sha256").ToLowerInvariant() }
$argsList=if ($Action -eq 'capture') {'--resolution 1800x1200 --max-fps 40'} else {'--headless --max-fps 30'}
$log="$root/$Action-$([DateTime]::UtcNow.Ticks).log"
$testPath=Join-Path $PSScriptRoot 'test-export.gd'
$arguments="$argsList --log-file `"$log`" --script `"$testPath`" --quit-after 5000"
$proc=Start-Process -Environment $environment -FilePath $exe -ArgumentList $arguments -WorkingDirectory $dir -WindowStyle Hidden -PassThru -RedirectStandardOutput "$log.out" -RedirectStandardError "$log.err"
if (!$proc.WaitForExit(165000)) { throw "Timeout (test PID $($proc.Id))" }
Get-Content "$log.out","$log.err" | Select-Object -First 24
$text=Get-Content $log -Raw
if ($proc.ExitCode -or $text -notmatch "PASS $Action" -or $text -match 'ERROR:|SCRIPT ERROR|FAILED ') {
    throw "Review $log (exit $($proc.ExitCode))"
}
if ($Action -eq 'learn') {
    (Get-FileHash "$run/state.bin").Hash | Set-Content "$root/save.sha256"
}

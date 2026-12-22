#requires -Version 7.3
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$Payload,
    [Parameter(Mandatory)][ValidatePattern('^\d+\.\d+\.\d+(-[a-z0-9.]+)?$')][string]$Version,
    [Parameter(Mandatory)][string]$MakeNSIS,
    [switch]$Package
)
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
$Payload = (Resolve-Path -LiteralPath $Payload).Path
$script = "$PSScriptRoot/tadpole-pond.nsi"
$destination = Join-Path (Split-Path $Payload) 'release'
$setup = Join-Path $destination 'TadpolePondSetup.exe'
$defines = @("/DPAYLOAD=$Payload","/DOUTPUT=$setup","/DVERSION=$Version")
$lines = & $MakeNSIS /PPO @defines $script
$listed = foreach ($line in $lines) {
    if ($line -match '^\s*File "([^"]+)"\s*$') {
        [IO.Path]::GetRelativePath($Payload,[IO.Path]::GetFullPath($Matches[1]))
    }
}
if ($listed.Count -ne 14) { throw 'Review unexpected NSIS payload count' }
$actual = foreach ($file in Get-ChildItem -LiteralPath $Payload -File -Recurse -Force) {
    if (!$file.Length -or $file.LinkType) { throw "Invalid file $file" }
    [IO.Path]::GetRelativePath($Payload,$file.FullName)
}
$diff = Compare-Object $listed $actual
if ($diff) { $diff | Out-Host; throw 'Payload does not match installer file list' }
# Refuse to ship local profile paths in native diagnostics, even if a
# compiler version ignores path trimming. Scan both narrow and wide strings.
foreach ($relative in 'flexible_tail_live.dll','food_learner/food_live_train.exe') {
    $bytes = [IO.File]::ReadAllBytes((Join-Path $Payload $relative))
    $pattern = '(?i)[a-z]:[\\/]Users[\\/]'
    if ([Text.Encoding]::Latin1.GetString($bytes) -match $pattern -or
        [Text.Encoding]::Unicode.GetString($bytes) -match $pattern) {
        throw "Local profile path in $relative. Rebuild from a neutral path before packaging."
    }
}
if (!$Package) { return }
if (Test-Path -LiteralPath $setup) {throw "Use a fresh release folder"}
New-Item -ItemType Directory -Path $destination -Force | Out-Null
& $MakeNSIS /WX /INPUTCHARSET UTF8 @defines $script
$hash = (Get-FileHash -LiteralPath $setup -Algorithm SHA256).Hash.ToLowerInvariant()
"$hash  TadpolePondSetup.exe" | Set-Content -Encoding ascii "$destination/SHA256SUMS.txt"
Get-Item -LiteralPath $setup

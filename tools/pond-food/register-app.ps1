# Lists Tadpole Pond (build/godot-pond) in the Godot Project Manager and removes the
# list entries of the apps it replaces (the FOOD preview and the CP2 swimming preview).
# Only list entries change; no project folder is touched. No desktop shortcuts.
# If the Project Manager is open, close and reopen it to see the change.
$cfg = Join-Path $env:APPDATA 'Godot\projects.cfg'
$repo = (Resolve-Path (Join-Path $PSScriptRoot '..\..\..\..')).Path -replace '\\', '/'
if (-not (Test-Path "$repo/build/godot-pond/project.godot")) { $repo = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path -replace '\\', '/' }
$app = "$repo/build/godot-pond"
$replaced = @("$repo/build/godot-food", "$repo/build/godot-preview-crossing")
Copy-Item $cfg "$cfg.before-tadpole-pond.bak" -Force
$sections = [regex]::Split((Get-Content $cfg -Raw), '(?m)^(?=\[)') | Where-Object { $_.Trim() }
$kept = $sections | Where-Object {
    $name = ([regex]::Match($_, '^\[(.*)\]')).Groups[1].Value
    -not ($replaced -contains $name) -and $name -ne $app
}
$text = (@("[$app]`r`n`r`nfavorite=true`r`n") + $kept) -join "`r`n"
Set-Content $cfg $text.TrimEnd() -NoNewline
Get-Content $cfg

# Requires the staged Swim & Feed Godot project. No Windows app or learner is launched.
param([string]$Project='build/win27b/project',[string]$Godot="$HOME/Godot/Godot_console.exe")
$ErrorActionPreference='Stop'
$dir='build/pond-browser/capture'
New-Item -ItemType Directory -Force $dir | Out-Null
Copy-Item "$Project/*.gd","$Project/*.gdshader","$Project/habitat.json" $dir
Copy-Item tools/pond-browser/capture.gd $dir
# First 80 ms browser frame from CP2-3320, not a checkpoint or animation.
Copy-Item tools/pond-browser/first-pose.json "$dir/pose.json"
(Get-Content "$Project/flexible_tail_preview.tscn" -Raw).Replace('res://pond_app.gd','res://capture.gd') | Set-Content "$dir/view.tscn"
@"
[application]
run/main_scene="res://view.tscn"
[display]
window/size/viewport_width=1280
window/size/viewport_height=960
[rendering]
renderer/rendering_method="gl_compatibility"
"@ | Set-Content "$dir/project.godot"
$before=Get-Date
& $Godot --path $dir --disable-vsync --quit-after 24 --minimized
if($LASTEXITCODE){throw 'Godot capture failed'}
foreach($file in 'pond.webp','still.webp','heads.webp'){
    $asset=Get-Item "$dir/$file"
    if($asset.LastWriteTime -lt $before -or !$asset.Length){throw "Missing new capture for $file"}
    $asset | Select-Object Name,Length
}

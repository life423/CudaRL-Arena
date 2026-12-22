param([string]$Project='build/win27b/project',[string]$Template='build/pond-browser/web.zip',[string]$Godot="$HOME/Godot/Godot_console.exe")
$ErrorActionPreference='Stop'
$dir='build/pond-browser/godot-view'
New-Item -ItemType Directory -Force $dir | Out-Null
Copy-Item "$Project/*.gd","$Project/*.gdshader","$Project/habitat.json" $dir
Copy-Item tools/pond-browser/web_view.gd $dir
(Get-Content "$Project/flexible_tail_preview.tscn" -Raw).Replace('res://pond_app.gd','res://web_view.gd') | Set-Content "$dir/view.tscn"
@"
[application]
run/main_scene="res://view.tscn"
run/max_fps=30
[display]
window/size/viewport_width=720
window/size/viewport_height=540
[rendering]
renderer/rendering_method="gl_compatibility"
renderer/rendering_method.mobile="gl_compatibility"
"@ | Set-Content "$dir/project.godot"
$zip=(Resolve-Path $Template).Path.Replace('\','/')
@"
[preset.0]
name="Web"
platform="Web"
runnable=true
export_filter="all_resources"
include_filter="habitat.json"
exclude_filter=""
[preset.0.options]
custom_template/release="$zip"
variant/extensions_support=false
variant/thread_support=false
html/canvas_resize_policy=0
html/focus_canvas_on_start=false
"@ | Set-Content "$dir/export_presets.cfg"
& $Godot --headless --path $dir --export-release Web ../pond.html
if($LASTEXITCODE){throw "Godot export failed"}

#!/usr/bin/env bash
# Builds the swimming preview Godot project: the main project (flexible-tail-preview)
# plus this folder's UI scripts (choice bars, bank-distance graph, minimap),
# chooser CP2-3320, motor h2-128 and the live bridge built with the whole-pond
# visit memory (cmake target flexible_tail_live in build/flexible-tail/live-native-stale).
# Usage: tools/pond-whole-pond/godot-preview/install-preview.sh [destination]
set -euo pipefail
repo=$(cd "$(dirname "$0")/../../.." && pwd)
src="$repo/tools/pond-whole-pond/godot-preview"
dest=${1:-"$repo/build/godot-preview-crossing"}
dll="$repo/build/flexible-tail/live-native-stale/Release/flexible_tail_live.dll"
godot=${GODOT:-"C:/Users/aiand/Godot/Godot_console.exe"}
[ -f "$dll" ] || { echo "Build the bridge first: cmake --build build/flexible-tail/live-native-stale --config Release --target flexible_tail_live" >&2; exit 1; }
mkdir -p "$dest"
# Everything from the main project except its editor cache.
(cd "$repo/flexible-tail-preview" && find . -path ./.godot -prune -o -type f -print) | while read -r f; do
    mkdir -p "$dest/$(dirname "$f")"; cp "$repo/flexible-tail-preview/$f" "$dest/$f"
done
cp "$src"/*.gd "$src"/*.tscn "$src/project.godot" "$dest/"
cp "$src"/live_data/* "$dest/live_data/"
# A uniquely named bridge, so an open Godot window holding the old DLL cannot block the install.
name="flexible_tail_live_$(date +%Y%m%d%H%M%S).dll"
cp "$dll" "$dest/addons/flexible_tail_live/bin/$name"
sed -i "s|res://addons/flexible_tail_live/bin/[^\"]*\.dll|res://addons/flexible_tail_live/bin/$name|" "$dest/addons/flexible_tail_live/flexible_tail_live.gdextension"
"$godot" --headless --path "$dest" --import >/dev/null 2>&1 || true
[ -d "$dest/.godot/imported" ] || { echo "Godot import failed in $dest" >&2; exit 1; }
echo "Swimming preview installed in $dest"

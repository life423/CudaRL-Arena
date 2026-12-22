#!/bin/sh
# Installs Tadpole Pond (Swim and Feed in one app) as its own Godot project,
# build/godot-pond in the main checkout, and lists it in the Project Manager.
# Base: the swimming preview (tools/pond-whole-pond/godot-preview: chooser CP2-3320,
# motor h2-128) plus this folder's app script, graph, food bridge and GPU learner.
# It copies; it never changes the other previews or their chooser/motor files.
#   sh tools/pond-food/install-preview.sh
set -e
W=$(cd "$(dirname "$0")/../.." && pwd)
M=$(cd "$W/../.." && pwd)
case "$W" in */.worktrees/*) ;; *) M=$W ;; esac
T=$M/build/godot-pond
SWIM=$W/tools/pond-whole-pond/godot-preview
MIRROR=$M/build/godot-preview-crossing/live_data # gait and starts shared with the swimming preview
F=$M/assets/research-evidence/pond-flexible-tail-three-depth-exploration-v1/qualification/fixtures
CHOOSER=preview-chooser-crossing-cp2-3320.bin
BASE_STATE=$M/build/whole-pond-runs/train-cp2/run/states/state-3320.bin
DANGER=$M/build/whole-pond-runs/train-cp2/run/states/cost-3320.bin # the swimmer's danger critic: the food learner's caution starts from it
GODOT=${GODOT:-/c/Users/aiand/Godot/Godot_console.exe}

mkdir -p "$T"
# The main project (scenes, shaders, recordings) without its editor cache or data.
(cd "$W/flexible-tail-preview" && tar --exclude=.godot --exclude=live_data -cf - .) | (cd "$T" && tar -xf -)
cp "$SWIM"/*.gd "$SWIM"/*.tscn "$SWIM/project.godot" "$T/"
rm -f "$T/capture_check.gd" "$T/parity_check.gd" "$T/pond_food.gd" "$T/food_check.gd"
# What the creature has learned (food_learner/run) is kept across reinstalls. If this
# build's learner cannot read it (a new state format), it is moved aside to
# food_learner/run-before-<time>, never deleted, and learning starts fresh.
FORMAT="food learner state 5, food senses 4"
RUN=$T/food_learner/run
if [ -d "$RUN" ] && [ -n "$(ls -A "$RUN" 2>/dev/null)" ] && [ "$(cat "$RUN/format.txt" 2>/dev/null)" != "$FORMAT" ]; then
    mv "$RUN" "$T/food_learner/run-before-$(date +%Y%m%d-%H%M%S)"
    echo "Saved the previous learning (another format) beside it in food_learner/"
fi
rm -rf "$T/live_data"
mkdir -p "$T/live_data" "$RUN" "$T/addons/flexible_tail_live/bin"
echo "$FORMAT" > "$RUN/format.txt"
cp "$MIRROR/fitted-gait.bin" "$MIRROR/straight-evaluation-starts.bin" "$T/live_data/"
cp "$SWIM/live_data/$CHOOSER" "$SWIM/live_data/preview-motor-heading-h2-128.bin" "$T/live_data/"
node -e '
const fs = require("fs");
const m = JSON.parse(fs.readFileSync(process.argv[1], "utf8"));
m.food_base_chooser_file = process.argv[3];
m.food = {schema: 3, note: "Feed mode: a food circuit added to the swimming chooser, trained live with native CUDA PPO in practice copies of the pond"};
fs.writeFileSync(process.argv[2], JSON.stringify(m, null, 2) + "\n");
' "$SWIM/live_data/exploration-deployment.json" "$T/live_data/exploration-deployment.json" "$CHOOSER"
# A uniquely named bridge, so an open Godot window holding the old DLL cannot block the install.
rm -f "$T"/addons/flexible_tail_live/bin/flexible_tail_live*.dll
dll="flexible_tail_live_$(date +%Y%m%d%H%M%S).dll"
cp "$W/build/bridge-food/Release/flexible_tail_live.dll" "$T/addons/flexible_tail_live/bin/$dll"
sed -i "s|res://addons/flexible_tail_live/bin/[^\"]*\.dll|res://addons/flexible_tail_live/bin/$dll|" "$T/addons/flexible_tail_live/flexible_tail_live.gdextension"
cp "$W/build/pond-food/Release/food_live_train.exe" "$T/food_learner/food_live_train.exe"
cp "$F/shore-72.bin" "$T/food_learner/starts-72.bin"
cp "$F/shore-75.bin" "$T/food_learner/starts-75.bin"
cp "$BASE_STATE" "$T/food_learner/base-state.bin"
cp "$DANGER" "$T/food_learner/danger-base.bin"
cp "$W/tools/pond-food/godot/"*.gd "$T/"
sed -i 's|path="res://flexible_tail_preview.gd" id="1"|path="res://pond_app.gd" id="1"|' "$T/flexible_tail_preview.tscn"
grep -q 'res://pond_app.gd' "$T/flexible_tail_preview.tscn" || { echo "scene script not replaced"; exit 1; }
sed -i 's|^config/name=.*|config/name="Tadpole Pond · Swim \& Feed"|' "$T/project.godot"
# The learner folder holds data files only; keep Godot from importing them.
touch "$T/food_learner/.gdignore"
# Import now so Run in the Project Manager works on the first click.
"$GODOT" --headless --path "$T" --import >/dev/null 2>&1 || true
test -d "$T/.godot/imported" || { echo "import failed"; exit 1; }
echo "Installed $T"

extends Control
## "What it's choosing": the chooser's own probabilities at its latest decision,
## summed over its two speeds, as seven bars from hard left to hard right.
## Display only; the bridge samples from exactly these probabilities.
const OFFSETS := 7 # heading offsets -90, -45, -20, 0, 20, 45, 90 degrees (positive = left)
var share := PackedFloat32Array([0, 0, 0, 1, 0, 0, 0])
var fast := 0.0
var chosen := -1 # bar index of the last sampled choice

func show_policy(probabilities: PackedFloat32Array, last_choice: int) -> void:
	if probabilities.size() < 2 * OFFSETS:
		return
	share.resize(OFFSETS)
	fast = 0.0
	for bar in range(OFFSETS):
		var offset := OFFSETS - 1 - bar # left on the left
		share[bar] = probabilities[offset] + probabilities[OFFSETS + offset]
		fast += probabilities[OFFSETS + offset]
	chosen = -1 if last_choice < 0 else OFFSETS - 1 - (last_choice % OFFSETS)
	queue_redraw()

func _draw() -> void:
	var font := get_theme_default_font()
	var small := 11
	var label_h := 14.0
	var top := 2.0
	var bottom := size.y - label_h
	var gap := 4.0
	var w := (size.x - gap * (OFFSETS - 1)) / OFFSETS
	for bar in range(OFFSETS):
		var x := bar * (w + gap)
		draw_rect(Rect2(x, top, w, bottom - top), Color("123c39"), true)
		var h := (bottom - top) * clampf(share[bar], 0.0, 1.0)
		var color := Color("ffe197") if bar == chosen else Color("a7e6ce")
		draw_rect(Rect2(x, bottom - h, w, h), color, true)
	var muted := Color("9cc9bb")
	draw_string(font, Vector2(0, size.y - 2), "Left", HORIZONTAL_ALIGNMENT_LEFT, -1, small, muted)
	draw_string(font, Vector2(0, size.y - 2), "Straight", HORIZONTAL_ALIGNMENT_CENTER, size.x, small, muted)
	draw_string(font, Vector2(0, size.y - 2), "Right", HORIZONTAL_ALIGNMENT_RIGHT, size.x, small, muted)

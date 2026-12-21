extends Control
## Distance from the swimmer to the bank over the last two minutes, as a slim
## full-width line along the bottom of the screen. The red line marks where the
## clearance guard would stop the swim (estimated live from the native clearance).
const WINDOW_S := 120.0
const STEP_S := 0.4
const TOP_CM := 30.0
var samples := PackedFloat32Array() # distance to the shoreline, cm
var last_time := -INF
var limit_cm := -1.0 # distance at which the native clearance reaches zero (estimate)

func clear() -> void:
	samples.clear()
	last_time = -INF
	queue_redraw()

func add(time: float, distance_cm: float, clearance_mm: Variant) -> void:
	if time < last_time:
		clear()
	if clearance_mm != null and float(clearance_mm) < 55.0:
		var estimate := distance_cm - float(clearance_mm) / 10.0
		limit_cm = estimate if limit_cm < 0.0 else minf(limit_cm, estimate)
	if time - last_time < STEP_S - 0.0001:
		return
	samples.append(distance_cm)
	var keep := int(WINDOW_S / STEP_S)
	if samples.size() > keep:
		samples = samples.slice(samples.size() - keep)
	last_time = time
	queue_redraw()

func _draw() -> void:
	var font := get_theme_default_font()
	draw_rect(Rect2(Vector2.ZERO, size), Color(0.03, 0.13, 0.13, 0.82), true)
	var left := 12.0
	var right := size.x - 12.0
	var top := 22.0
	var bottom := size.y - 8.0
	var y_of := func(cm: float) -> float: return bottom - (bottom - top) * clampf(cm / TOP_CM, 0.0, 1.0)
	for cm in [10.0, 20.0]:
		draw_line(Vector2(left, y_of.call(cm)), Vector2(right, y_of.call(cm)), Color(1, 1, 1, 0.08), 1.0)
	if limit_cm > 0.0:
		var y: float = y_of.call(limit_cm)
		draw_line(Vector2(left, y), Vector2(right, y), Color(1.0, 0.45, 0.4, 0.75), 1.5)
		draw_string(font, Vector2(right - 120, y - 3), "bank stop", HORIZONTAL_ALIGNMENT_RIGHT, 120, 11, Color(1.0, 0.6, 0.55))
	var muted := Color("9cc9bb")
	var heading := "Distance to the nearest bank · last 2 minutes"
	if not samples.is_empty():
		var now := samples[samples.size() - 1]
		heading += (" · now 30+ cm" if now >= 29.9 else " · now %.0f cm" % now)
	draw_string(font, Vector2(left, 15), heading, HORIZONTAL_ALIGNMENT_LEFT, -1, 12, Color("cfeee2"))
	draw_string(font, Vector2(right - 60, 15), "30 cm", HORIZONTAL_ALIGNMENT_RIGHT, 60, 11, muted)
	if samples.size() < 2:
		return
	var keep := WINDOW_S / STEP_S
	var line := PackedVector2Array()
	for i in range(samples.size()):
		var x := right - (right - left) * float(samples.size() - 1 - i) / keep
		line.append(Vector2(x, y_of.call(samples[i])))
	draw_polyline(line, Color("a7e6ce"), 2.0, true)
	draw_circle(line[line.size() - 1], 3.5, Color("ffe197"))

extends PanelContainer
## The graph docked along the bottom of the pond: two series on a shared x-axis,
## each with its own y-axis (left and right). Straight lines through a rolling
## average, gridlines, a value readout under the pointer, a legend that toggles
## each line, Recent / All ranges and a collapse button. The owner supplies the
## data (set_data) and the header's view switch (set_views).

signal view_changed(index: int)
signal collapsed_changed(collapsed: bool)

const HEADER_H := 40.0
const BODY_H := 146.0
const MINT := Color("a6ebce")
const ORANGE := Color("f0a35e")
const TEXT := Color("eff8ed")
const MUTED := Color("9cc9bb")
const GRID := Color(1, 1, 1, 0.07)
const RECENT_POINTS := 60

class Series:
	var name := ""
	var unit := ""          # shown after the value, e.g. " s"
	var axis := ""          # axis caption, e.g. "pellets / h"
	var color := Color.WHITE
	var dashed := false
	var lower_is_better := false
	var shown := true
	var decimals := 1

var title := Label.new()
var views := HBoxContainer.new()
var range_button := Button.new()
var collapse_button := Button.new()
var legend := HBoxContainer.new()
var plot := Control.new()
var legend_buttons: Array[Button] = []
var series: Array[Series] = [Series.new(), Series.new()]
var xs := PackedFloat32Array()
var values: Array[PackedFloat32Array] = [PackedFloat32Array(), PackedFloat32Array()]
var pending := NAN       # a provisional last value for series 1 (an unfinished wait), drawn dashed to "now"
var pending_x := NAN
var x_caption := ""
var x_is_time := false
var smoothing := 10
var empty_text := ""
var recent := true
var collapsed := false
var hover_x := -1.0

func _ready() -> void:
	var frame := StyleBoxFlat.new()
	frame.bg_color = Color(0.03, 0.13, 0.13, 0.88)
	frame.set_corner_radius_all(10)
	frame.content_margin_left = 12
	frame.content_margin_right = 12
	frame.content_margin_top = 4
	frame.content_margin_bottom = 8
	add_theme_stylebox_override("panel", frame)
	var column := VBoxContainer.new()
	column.add_theme_constant_override("separation", 2)
	add_child(column)
	var header := HBoxContainer.new()
	header.custom_minimum_size.y = HEADER_H
	header.add_theme_constant_override("separation", 8)
	column.add_child(header)
	title.add_theme_font_size_override("font_size", 14)
	title.add_theme_color_override("font_color", TEXT)
	title.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	title.vertical_alignment = VERTICAL_ALIGNMENT_CENTER
	header.add_child(title)
	views.add_theme_constant_override("separation", 0)
	header.add_child(views)
	range_button.text = "Recent"
	range_button.tooltip_text = "Recent: the last %d points. All: everything since the start." % RECENT_POINTS
	range_button.pressed.connect(func():
		recent = not recent
		range_button.text = "Recent" if recent else "All"
		plot.queue_redraw())
	_style(range_button, false)
	header.add_child(range_button)
	collapse_button.text = "−"
	collapse_button.tooltip_text = "Hide the graph"
	collapse_button.custom_minimum_size = Vector2(40, 34)
	collapse_button.pressed.connect(func(): set_collapsed(not collapsed))
	_style(collapse_button, false)
	header.add_child(collapse_button)
	legend.add_theme_constant_override("separation", 14)
	column.add_child(legend)
	for i in 2:
		var b := Button.new()
		b.flat = true
		b.alignment = HORIZONTAL_ALIGNMENT_LEFT
		b.add_theme_font_size_override("font_size", 13)
		b.tooltip_text = "Show or hide this line"
		b.pressed.connect(_toggle_series.bind(i))
		b.focus_mode = Control.FOCUS_ALL
		legend.add_child(b)
		legend_buttons.append(b)
	plot.custom_minimum_size.y = BODY_H - 34
	plot.size_flags_vertical = Control.SIZE_EXPAND_FILL
	plot.mouse_filter = Control.MOUSE_FILTER_PASS
	plot.draw.connect(_draw_plot)
	plot.gui_input.connect(_plot_input)
	plot.mouse_exited.connect(func():
		hover_x = -1.0
		plot.queue_redraw())
	column.add_child(plot)
	series[0].color = MINT
	series[1].color = ORANGE
	series[1].dashed = true

func wanted_height() -> float:
	return HEADER_H + 12.0 if collapsed else HEADER_H + BODY_H

func set_collapsed(on: bool) -> void:
	collapsed = on
	legend.visible = not on
	plot.visible = not on
	range_button.visible = not on
	collapse_button.text = "+" if on else "−"
	collapse_button.tooltip_text = "Show the graph" if on else "Hide the graph"
	collapsed_changed.emit(on)

# Header buttons that switch what the graph shows (segmented, one pressed).
func set_views(labels: PackedStringArray, selected: int, tips: PackedStringArray = PackedStringArray()) -> void:
	for child in views.get_children():
		child.queue_free()
	var group := ButtonGroup.new()
	for i in labels.size():
		var b := Button.new()
		b.text = labels[i]
		b.toggle_mode = true
		b.button_group = group
		b.button_pressed = i == selected
		if i < tips.size():
			b.tooltip_text = tips[i]
		_style(b, true, i == 0, i == labels.size() - 1)
		b.pressed.connect(func(): view_changed.emit(i))
		views.add_child(b)
	views.visible = labels.size() > 1

func configure(heading: String, a: Dictionary, b: Dictionary, x_label: String, time_axis: bool, empty: String, smooth: int) -> void:
	title.text = heading
	for i in 2:
		var d: Dictionary = [a, b][i]
		series[i].name = d.get("name", "")
		series[i].unit = d.get("unit", "")
		series[i].axis = d.get("axis", "")
		series[i].lower_is_better = d.get("lower_is_better", false)
		series[i].decimals = d.get("decimals", 1)
	x_caption = x_label
	x_is_time = time_axis
	empty_text = empty
	smoothing = maxi(1, smooth)
	set_data(PackedFloat32Array(), PackedFloat32Array(), PackedFloat32Array())

func set_data(x: PackedFloat32Array, a: PackedFloat32Array, b: PackedFloat32Array, wait := NAN, wait_x := NAN) -> void:
	xs = x
	values[0] = a
	values[1] = b
	pending = wait
	pending_x = wait_x
	_update_legend()
	plot.queue_redraw()

func _toggle_series(i: int) -> void:
	series[i].shown = not series[i].shown
	_update_legend()
	plot.queue_redraw()

# Rolling mean over the last `smoothing` points (fewer at the start).
func _smoothed(v: PackedFloat32Array) -> PackedFloat32Array:
	var out := PackedFloat32Array()
	out.resize(v.size())
	var sum := 0.0
	for i in v.size():
		sum += v[i]
		if i >= smoothing:
			sum -= v[i - smoothing]
		out[i] = sum / float(mini(i + 1, smoothing))
	return out

func _update_legend() -> void:
	for i in 2:
		var s := series[i]
		var text := "●  " + s.name
		var smooth := _smoothed(values[i])
		var current := NAN
		if i == 1 and not is_nan(pending):
			current = pending
		elif not smooth.is_empty():
			current = smooth[smooth.size() - 1]
		if not is_nan(current):
			text += "  " + _format(current, s) + s.unit
			if smooth.size() > smoothing:
				var before := smooth[smooth.size() - 1 - smoothing]
				var change := current - before
				if absf(change) > 0.03 * maxf(absf(before), 1.0):
					text += "  ↑" if change > 0.0 else "  ↓"
		var b := legend_buttons[i]
		b.text = text
		var c := s.color if s.shown else Color(s.color, 0.35)
		for key in ["font_color", "font_hover_color", "font_pressed_color", "font_focus_color", "font_hover_pressed_color"]:
			b.add_theme_color_override(key, c)

func _format(v: float, s: Series) -> String:
	if s.decimals == 0:
		return "%d" % roundi(v)
	return ("%." + str(s.decimals) + "f") % v

func _plot_input(event: InputEvent) -> void:
	if event is InputEventMouseMotion:
		hover_x = event.position.x
		plot.queue_redraw()

func _window() -> Vector2i:
	var n := xs.size()
	var first := maxi(0, n - RECENT_POINTS) if recent else 0
	return Vector2i(first, n)

func _x_text(x: float) -> String:
	if not x_is_time:
		return "%d" % roundi(x)
	var s := floori(x + 0.0001)
	return "%d:%02d" % [s / 60, s % 60] if s < 3600 else "%d:%02d:%02d" % [s / 3600, (s / 60) % 60, s % 60]

# Axes, gridlines and the hint before there are two points to join.
func _draw_empty_axes(font: Font, area: Rect2) -> void:
	for g in 5:
		var y := area.end.y - area.size.y * g / 4.0
		plot.draw_line(Vector2(area.position.x, y), Vector2(area.end.x, y), GRID, 1.0)
		plot.draw_string(font, Vector2(0, y + 4), "%d" % (g * 5), HORIZONTAL_ALIGNMENT_RIGHT, area.position.x - 6, 11, Color(MINT, 0.85))
		plot.draw_string(font, Vector2(area.end.x + 6, y + 4), "%d" % (g * 15), HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Color(ORANGE, 0.85))
	plot.draw_line(Vector2(area.position.x, area.end.y), area.end, Color(series[0].color, 0.8), 2.0)
	plot.draw_string(font, Vector2(0, 9), series[0].axis, HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Color(MINT, 0.75))
	plot.draw_string(font, Vector2(area.end.x - 120, 9), series[1].axis, HORIZONTAL_ALIGNMENT_RIGHT, 160, 11, Color(ORANGE, 0.75))
	plot.draw_string(font, Vector2(area.position.x, plot.size.y - 2), x_caption, HORIZONTAL_ALIGNMENT_CENTER, area.size.x, 11, Color(MUTED, 0.85))
	plot.draw_string(font, Vector2(area.position.x, area.position.y + area.size.y * 0.45), empty_text,
		HORIZONTAL_ALIGNMENT_CENTER, area.size.x, 13, TEXT)

func _tick(v: float, top: float) -> String:
	return "%d" % roundi(v) if top >= 8.0 else "%.1f" % v

func _nice(span: float) -> float:
	var raw := maxf(span, 1e-6) / 4.0
	var p := pow(10.0, floor(log(raw) / log(10.0)))
	for m in [1.0, 2.0, 2.5, 5.0, 10.0]:
		if raw <= m * p:
			return m * p
	return 10.0 * p

func _draw_plot() -> void:
	var font := get_theme_default_font()
	var area := Rect2(Vector2(44, 16), plot.size - Vector2(88, 46))
	var w := _window()
	var count := w.y - w.x
	if count < 2:
		_draw_empty_axes(font, area)
		return
	var x0 := xs[w.x]
	var x1 := xs[w.y - 1]
	if not is_nan(pending_x):
		x1 = maxf(x1, pending_x)
	if x1 - x0 < 1e-6:
		x1 = x0 + 1.0
	var smooth: Array[PackedFloat32Array] = [_smoothed(values[0]), _smoothed(values[1])]
	var tops := [1.0, 1.0]
	for i in 2:
		for k in range(w.x, w.y):
			tops[i] = maxf(tops[i], smooth[i][k])
		if i == 1 and not is_nan(pending):
			tops[i] = maxf(tops[i], pending)
		var step := _nice(tops[i] * 1.1)
		tops[i] = ceil(tops[i] * 1.1 / step) * step
	var px := func(x: float) -> float: return area.position.x + area.size.x * (x - x0) / (x1 - x0)
	var py := func(v: float, i: int) -> float: return area.end.y - area.size.y * clampf(v / tops[i], 0.0, 1.0)
	# Gridlines and both y-axes (four even steps; left in mint, right in orange).
	for g in 5:
		var y := area.end.y - area.size.y * g / 4.0
		plot.draw_line(Vector2(area.position.x, y), Vector2(area.end.x, y), GRID, 1.0)
		plot.draw_string(font, Vector2(0, y + 4), _tick(tops[0] * g / 4.0, tops[0]),
			HORIZONTAL_ALIGNMENT_RIGHT, area.position.x - 6, 11, Color(MINT, 0.85))
		plot.draw_string(font, Vector2(area.end.x + 6, y + 4), _tick(tops[1] * g / 4.0, tops[1]),
			HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Color(ORANGE, 0.85))
	plot.draw_string(font, Vector2(0, 9), series[0].axis, HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Color(MINT, 0.75))
	plot.draw_string(font, Vector2(area.end.x - 120, 9), series[1].axis, HORIZONTAL_ALIGNMENT_RIGHT, 120 + 40, 11, Color(ORANGE, 0.75))
	# x-axis: a few labels and its caption.
	for t in 5:
		var x := x0 + (x1 - x0) * t / 4.0
		plot.draw_string(font, Vector2(px.call(x) - 40, area.end.y + 13), _x_text(x), HORIZONTAL_ALIGNMENT_CENTER, 80, 11, MUTED)
	plot.draw_string(font, Vector2(area.position.x, plot.size.y - 2), x_caption, HORIZONTAL_ALIGNMENT_CENTER, area.size.x, 11, Color(MUTED, 0.85))
	# Lines: straight segments between averaged points.
	for i in 2:
		if not series[i].shown:
			continue
		var line := PackedVector2Array()
		for k in range(w.x, w.y):
			line.append(Vector2(px.call(xs[k]), py.call(smooth[i][k], i)))
		if line.size() == 1:
			plot.draw_circle(line[0], 3.0, series[i].color)
		elif series[i].dashed:
			for k in range(line.size() - 1):
				plot.draw_dashed_line(line[k], line[k + 1], series[i].color, 2.0, 6.0, true, true)
		else:
			plot.draw_polyline(line, series[i].color, 2.0, true)
		if not line.is_empty():
			plot.draw_circle(line[line.size() - 1], 3.0, series[i].color)
		if i == 1 and not is_nan(pending) and not is_nan(pending_x) and not line.is_empty():
			var now := Vector2(px.call(pending_x), py.call(pending, i))
			plot.draw_line(line[line.size() - 1], now, Color(series[i].color, 0.5), 1.5, true)
			plot.draw_circle(now, 4.0, Color(series[i].color, 0.5))
			plot.draw_string(font, now + Vector2(-70, -8), "waiting %ds" % roundi(pending), HORIZONTAL_ALIGNMENT_RIGHT, 64, 11, series[i].color)
	# Readout under the pointer.
	if hover_x >= area.position.x and hover_x <= area.end.x:
		var best := w.x
		for k in range(w.x, w.y):
			if absf(px.call(xs[k]) - hover_x) < absf(px.call(xs[best]) - hover_x):
				best = k
		var gx: float = px.call(xs[best])
		plot.draw_line(Vector2(gx, area.position.y), Vector2(gx, area.end.y), Color(1, 1, 1, 0.25), 1.0)
		var lines := PackedStringArray([("Update " if not x_is_time else "At ") + _x_text(xs[best])])
		var colors := [TEXT]
		for i in 2:
			if series[i].shown:
				lines.append("%s  %s%s" % [series[i].name, _format(smooth[i][best], series[i]), series[i].unit])
				colors.append(series[i].color)
		var box := Vector2(190, 8 + 15 * lines.size())
		var at := Vector2(clampf(gx + 10, area.position.x, area.end.x - box.x), area.position.y + 4)
		var bubble := StyleBoxFlat.new()
		bubble.bg_color = Color(0.05, 0.2, 0.19, 0.95)
		bubble.set_corner_radius_all(6)
		plot.draw_style_box(bubble, Rect2(at, box))
		for j in lines.size():
			plot.draw_string(font, at + Vector2(8, 16 + 15 * j), lines[j], HORIZONTAL_ALIGNMENT_LEFT, -1, 12, colors[j])

func _style(button: Button, segment: bool, first := false, last := false) -> void:
	button.custom_minimum_size.y = 34
	button.add_theme_font_size_override("font_size", 12)
	for state in ["normal", "hover", "pressed", "focus"]:
		var s := StyleBoxFlat.new()
		s.content_margin_left = 10
		s.content_margin_right = 10
		var r := 8
		if segment:
			s.corner_radius_top_left = r if first else 0
			s.corner_radius_bottom_left = r if first else 0
			s.corner_radius_top_right = r if last else 0
			s.corner_radius_bottom_right = r if last else 0
		else:
			s.set_corner_radius_all(r)
		match state:
			"normal": s.bg_color = Color("205049")
			"hover": s.bg_color = Color("285e50")
			"pressed": s.bg_color = MINT if segment else Color("316e60")
			"focus":
				s.draw_center = false
				s.set_border_width_all(2)
				s.border_color = Color("ffe197")
		button.add_theme_stylebox_override(state, s)
	button.add_theme_color_override("font_color", TEXT)
	button.add_theme_color_override("font_hover_color", TEXT)
	button.add_theme_color_override("font_pressed_color", Color("173e35") if segment else TEXT)
	button.add_theme_color_override("font_hover_pressed_color", Color("173e35") if segment else TEXT)
	button.add_theme_color_override("font_focus_color", TEXT)

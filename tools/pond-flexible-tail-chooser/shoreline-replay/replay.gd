extends Control

const ACTUAL := Color("#a8f6d6")
const FORECAST := Color("#ffc680")
const INK := Color("#203c40")
const MODES := ["sweep", "current", "body"]
var traces: Dictionary
var chart: Texture2D
var playhead := 0.0
var end_time := 0.0
var playing := true
var overlay := "sweep"
var scroll := HSlider.new()
var toggle := Button.new()
var mode := OptionButton.new()
var readout := Label.new()

func _ready() -> void:
	traces = JSON.parse_string(FileAccess.get_file_as_string("res://replay.json"))
	end_time = float(traces.actual.back()[0])
	var img := Image.create_empty(81, 81, false, Image.FORMAT_RGB8)
	for z in 81:
		for x in 81:
			var bed := float(traces.map[z * 81 + x])
			var shade := clampf((bed + 150.0) / 135.0, 0.0, 1.0)
			var col := Color("#103b44").lerp(Color("#777451"), shade)
			if bed >= -72.0:
				col = col.lerp(Color("#a79168"), 0.42)
			img.set_pixel(x, z, col)
	chart = ImageTexture.create_from_image(img)
	var bar := HBoxContainer.new()
	add_child(bar)
	bar.set_anchors_and_offsets_preset(Control.PRESET_BOTTOM_WIDE)
	bar.offset_left = 24
	bar.offset_right = -24
	bar.offset_top = -66
	bar.offset_bottom = -18
	bar.add_theme_constant_override("separation", 12)
	bar.add_child(toggle)
	toggle.custom_minimum_size.x = 92
	toggle.pressed.connect(_toggle)
	bar.add_child(scroll)
	scroll.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	scroll.size_flags_vertical = Control.SIZE_SHRINK_CENTER
	scroll.min_value = 0
	scroll.max_value = end_time
	scroll.step = 0.00001
	scroll.value_changed.connect(_seek)
	scroll.drag_started.connect(func(): playing = false)
	bar.add_child(mode)
	for label in ["Measured tail sweep", "Current forecast", "Body orientation"]:
		mode.add_item(label)
	mode.item_selected.connect(func(index): overlay = MODES[index]; queue_redraw())
	add_child(readout)
	readout.position = Vector2(24, 62)
	readout.add_theme_font_size_override("font_size", 18)
	_refresh()

func _seek(t: float) -> void:
	playhead = clampf(t, 0, end_time)
	_refresh()

func _toggle() -> void:
	if playhead >= end_time:
		playhead = 0.0
		playing = true
	else:
		playing = not playing
	_refresh()

func _process(delta: float) -> void:
	if playing:
		playhead = minf(end_time, playhead + delta)
		if playhead >= end_time:
			playing = false
		_refresh()

func _refresh() -> void:
	scroll.set_value_no_signal(playhead)
	toggle.text = "Replay" if playhead >= end_time else ("Pause" if playing else "Play")
	readout.text = "%.2f s  ·  %s" % [playhead, "Protective stop at tail root" if playhead >= end_time else "Recorded swim  ·  +8°/s counterclockwise"]
	queue_redraw()

func _sample(track: Array, t: float) -> Array:
	var lo := 0
	var hi := track.size()-1
	while hi-lo > 1:
		var mid := (lo+hi) >> 1
		if track[mid][0] <= t:
			lo = mid
		else:
			hi = mid
	var a: Array = track[lo]
	var b: Array = track[hi]
	var u := clampf((t-float(a[0])) / (float(b[0])-float(a[0])),0,1)
	var result := [t]
	for i in range(1,a.size()):
		result.append(lerpf(a[i],b[i],u))
	return result

func _point(row: Array, i: int, rect: Rect2) -> Vector2:
	return rect.position + Vector2(row[1+2*i]-360.0,row[2+2*i]+390.0)*rect.size/240.0

func _draw() -> void:
	if not chart:
		return
	var font := ThemeDB.fallback_font
	draw_string(font,Vector2(24,48),"Shoreline turn replay",HORIZONTAL_ALIGNMENT_LEFT,-1,30,Color.WHITE)
	var available := size - Vector2(48,204)
	var side := minf(available.x,available.y)
	var rect := Rect2(Vector2((size.x-side)*0.5,102),Vector2(side,side))
	draw_texture_rect(chart,rect,false)
	for key in ["actual", overlay]:
		var color := ACTUAL if key=="actual" else FORECAST
		var track: Array = traces[key]
		var pose := _sample(track,playhead)
		var path := PackedVector2Array()
		for r in track:
			if r[0] > playhead:
				break
			path.append(_point(r,0,rect))
		path.append(_point(pose,0,rect))
		if path.size()>1:
			draw_polyline(path,color.darkened(0.24),2,true)
		var spine := PackedVector2Array()
		for i in range((pose.size()-1)>>1):
			spine.append(_point(pose,i,rect))
		if key=="actual":
			draw_polyline(spine,ACTUAL,5,true)
			draw_circle(spine[0],8,ACTUAL,true,-1,true)
			draw_circle(spine[-1],3,ACTUAL,true,-1,true)
		else:
			for i in range(spine.size()-1):
				draw_dashed_line(spine[i],spine[i+1],FORECAST,2,4,true,true)
			draw_arc(spine[0],11,0,TAU,32,FORECAST,2,true)
	if playhead>=end_time:
		var stopped := _sample(traces.actual,end_time)
		draw_arc(_point(stopped,1,rect),11,0,TAU,32,Color.WHITE,2,true)
	var y := size.y-82
	draw_string(font,Vector2(24,y),"●  Actual swimmer",HORIZONTAL_ALIGNMENT_LEFT,-1,16,ACTUAL)
	draw_string(font,Vector2(196,y),"◌  Forecast",HORIZONTAL_ALIGNMENT_LEFT,-1,16,FORECAST)
	draw_string(font,Vector2(size.x-240,y),"Lighter bed = shallower water",HORIZONTAL_ALIGNMENT_LEFT,-1,15,Color.WHITE)


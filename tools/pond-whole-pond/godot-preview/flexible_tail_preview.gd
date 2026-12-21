extends Node3D
## The native simulator owns every live decision and physical state.
## Replays only supply recorded poses to the same renderer.

const Locator := preload("res://pond_locator.gd")
const ThinkingBars := preload("res://thinking_bars.gd")
const BankGraph := preload("res://bank_graph.gd")
var bank_graph: Control
var thinking_box: VBoxContainer
var thinking: Control
var bank_clock: Label
const Recording := preload("res://swim_recording.gd")
const LIVE_DATA := "res://live_data/"
const METRES_PER_UNIT := 0.01
const SPINE_POINTS := 7
const RING_SIDES := 12
const SAMPLES_PER_SPAN := 3
const ZOOM_STEP := 1.16
const UI_SURFACE := Color("205049")
const UI_TEXT := Color("eff8ed")
const UI_ACCENT := Color("a6ebce")
const SPEEDS := [1.0, 2.0, 4.0, 8.0]
const RECORDINGS := ["Study · Pond start", "Study · Northeast", "Study · West", "Study · Southwest",
		"Skill · Swim", "Skill · Turn", "Skill · Hold"]

@onready var camera: Camera3D = $Camera3D
@onready var sidebar: ScrollContainer = %Sidebar
@onready var locator: Locator = %Locator
@onready var timeline: HSlider = %Timeline
@onready var play: Button = %Play
@onready var zoom_in: Button = %ZoomIn
@onready var zoom_out: Button = %ZoomOut
@onready var pond_view: Button = %PondView
@onready var rate: OptionButton = %Rate
@onready var recordings: OptionButton = %Recording

var live_motor: Object
var live_snapshot: Dictionary = {}
var previous: Dictionary = {}
var live_accumulator := 0.0
var live_step_s := 0.08
var live_error := ""
var live_chooser_label := ""
var live_motor_label := "88"
var live_policy_heading := "Installed live policy"
var saved_route := PackedVector2Array()
var saved_sample := -INF
var recorded := Recording.new()
var reviewing := false
var playing := false
var was_playing := false
var elapsed := 0.0
var last_pinch_frame := -1
var last_pinch_factor := 0.0
var last_pinch_position := Vector2.INF
var follow_center := Vector3.ZERO
var showing_pond := false
var zoom_span := 20.0
var close_span := 20.0
var pond_span := 145.0
var habitat := preload("res://pond_landscape.gd").new()
var head := Node3D.new()
var tail_view := MeshInstance3D.new()
var tail := ImmediateMesh.new()
var creature_marker := MeshInstance3D.new()
var route_view := MeshInstance3D.new()
var route := ImmediateMesh.new()
var route_sample := NAN
var route_depth := 0.0

func _ready() -> void:
	get_viewport().msaa_3d = Viewport.MSAA_4X
	_build_world()
	for button in [%Play, %Restart, %PondView, %ZoomIn, %ZoomOut, %SwitchMode, %Rate,
			%Details, %Recording, %StudyRoutes, %LoopReplay, %HideControls, %ShowControls, %ShowPath]:
		_style_button(button)
	_style_timeline()
	for speed in SPEEDS:
		rate.add_item("%d× speed" % speed)
	for label in RECORDINGS:
		recordings.add_item(label)
	play.pressed.connect(_toggle_play)
	%Restart.pressed.connect(_restart)
	%ShowPath.toggled.connect(_show_path)
	%SwitchMode.pressed.connect(_switch_mode)
	%Details.toggled.connect(func(open: bool): %Options.visible = open)
	%HideControls.pressed.connect(_toggle_controls)
	%ShowControls.pressed.connect(_toggle_controls)
	recordings.item_selected.connect(_open_recording)
	%StudyRoutes.pressed.connect(_toggle_study_routes)
	%LoopReplay.toggled.connect(func(enabled: bool):
		%LoopReplay.text = "Loop replay · On" if enabled else "Loop replay · Off")
	timeline.value_changed.connect(_seek)
	pond_view.pressed.connect(_toggle_pond_view)
	zoom_in.pressed.connect(_zoom_by.bind(1.0 / ZOOM_STEP))
	zoom_out.pressed.connect(_zoom_by.bind(ZOOM_STEP))
	get_viewport().size_changed.connect(_fit_camera)
	_build_mind_panel()
	_fit_camera()
	zoom_span = close_span
	_load_live()
	_show_live()

func _load_live() -> void:
	# Run can precede the first editor import on a fresh checkout.
	if not ClassDB.class_exists(&"FlexibleTailLive"):
		GDExtensionManager.load_extension("res://addons/flexible_tail_live/flexible_tail_live.gdextension")
	if not ClassDB.class_exists(&"FlexibleTailLive"):
		live_error = "Live simulator unavailable. Choose Latest replay to watch a recorded swim."
		return
	var manifest: Variant = JSON.parse_string(FileAccess.get_file_as_string(LIVE_DATA + "exploration-deployment.json"))
	if not manifest is Dictionary or manifest.get("active_chooser_file", "").is_empty():
		live_error = "The live policy manifest is missing or invalid."
		return
	live_chooser_label = manifest.get("active_chooser_label", manifest.active_chooser_file)
	live_motor_label = manifest.get("active_motor_label", "88")
	live_policy_heading = manifest.get("policy_heading", "Installed live policy")
	var dir := ProjectSettings.globalize_path(LIVE_DATA)
	live_motor = ClassDB.instantiate(&"FlexibleTailLive")
	if not live_motor.load_autonomous(dir + "fitted-gait.bin", dir + manifest.get("active_motor_file", "exploration-motor-88.bin"),
			dir + manifest.active_chooser_file, dir + "straight-evaluation-starts.bin"):
		live_error = live_motor.get_error()
		if live_error.is_empty():
			live_error = "Could not load the live swimmer."
		live_motor = null
		return
	live_snapshot = live_motor.snapshot()
	previous = live_snapshot
	live_step_s = live_snapshot.control_s
	was_playing = true

func _show_live() -> void:
	reviewing = false
	locator.show_study_routes([])
	%StudyRoutes.text = "Show all 30-minute routes"
	%Replay.hide()
	%SwitchMode.text = "Latest replay"
	%Source.text = "LIVE"
	%Source.add_theme_color_override("font_color", UI_ACCENT)
	locator.trail = saved_route
	locator.last_sample = saved_sample
	playing = was_playing and live_error.is_empty()
	if not live_snapshot.is_empty():
		_draw_live()
	_error(live_error)

func _switch_mode() -> void:
	if reviewing:
		_show_live()
		return
	was_playing = playing
	saved_route = locator.trail.duplicate()
	saved_sample = locator.last_sample
	reviewing = true
	%Replay.show()
	%SwitchMode.text = "Back to live"
	%Source.text = "REPLAY"
	%Source.add_theme_color_override("font_color", Color("ffe197"))
	if recordings.selected >= Recording.SWIMS.size():
		recordings.select(0)
	_open_recording(recordings.selected)
	sidebar.call_deferred("ensure_control_visible", timeline)

func _open_recording(index: int) -> void:
	playing = false
	var clip := Recording.new()
	if not clip.load_swim(index):
		_error("This recording is unavailable. Choose another swim.")
		return
	recorded = clip
	timeline.max_value = recorded.duration
	timeline.tooltip_text = "Seek through %s of recorded swimming" % _time_label(recorded.duration)
	%Info.text = recorded.description
	_seek(0.0)
	playing = true
	_error("")

func _toggle_study_routes() -> void:
	if not locator.study_routes.is_empty():
		locator.show_study_routes([])
		%StudyRoutes.text = "Show all 30-minute routes"
		%Info.text = recorded.description
		return
	var routes: Array[PackedVector2Array] = []
	for index in Recording.SWIMS.size():
		var clip := Recording.new()
		if not clip.load_swim(index):
			_error("A 30-minute study recording is unavailable.")
			return
		routes.append(clip.path())
	locator.show_study_routes(routes)
	%StudyRoutes.text = "Hide full routes"
	%Info.text = "Four recorded 30-minute runs\nMint · Pond start  |  Gold · Northeast\nCoral · West  |  Blue · Southwest\nResearch split 2; not the installed chooser"

func _error(problem: String) -> void:
	var failed := not problem.is_empty()
	%Error.text = problem
	%Error.visible = failed
	play.disabled = failed
	timeline.editable = not failed
	%Restart.disabled = failed and (reviewing or not live_motor)
	if failed:
		playing = false
		if reviewing or live_snapshot.is_empty():
			head.hide()
			tail_view.hide()
			creature_marker.hide()
			locator.clear_route()
			%Speed.text = "Unavailable"
			%Clock.text = "—"
		sidebar.call_deferred("ensure_control_visible", %Error)
	_update_controls()

func _toggle_play() -> void:
	if play.disabled:
		return
	if reviewing and elapsed >= recorded.duration:
		_seek(0.0)
	playing = not playing
	_update_controls()

func _update_controls() -> void:
	play.text = "Pause" if playing else "Resume"
	if play.disabled:
		play.text = "Stopped"
	elif reviewing and elapsed >= recorded.duration:
		play.text = "Replay"

func _restart() -> void:
	if %Restart.disabled:
		return
	if reviewing:
		_seek(0.0)
		playing = true
		_update_controls()
		return
	if live_motor.reset():
		live_snapshot = live_motor.snapshot()
		previous = live_snapshot
		live_accumulator = 0.0
		saved_route = PackedVector2Array()
		saved_sample = -INF
		live_error = ""
		was_playing = true
		_show_live()
	else:
		live_error = "Unable to restart the live swimmer."
		_error(live_error)

func _seek(time: float) -> void:
	if not reviewing:
		return
	elapsed = clampf(time, 0.0, recorded.duration)
	locator.clear_route()
	var t := maxf(0.0, elapsed - locator.TRAIL_STEP * locator.SEEK_POINTS)
	while t < elapsed:
		locator.locate(recorded.center(t), t)
		t += locator.TRAIL_STEP
	_draw_recording()
	_update_controls()

func _process(delta: float) -> void:
	if not playing:
		return
	var advance: float = delta * SPEEDS[rate.selected]
	if reviewing:
		elapsed += advance
		if elapsed >= recorded.duration:
			if %LoopReplay.button_pressed:
				elapsed = fposmod(elapsed, recorded.duration)
				locator.clear_route()
			else:
				elapsed = recorded.duration
				playing = false
		_draw_recording()
		_update_controls()
		return
	# Process complete native intervals. Cap catch-up after a window stall.
	live_accumulator = minf(live_accumulator + advance, 8.0 * live_step_s)
	var due := floori(live_accumulator / live_step_s + 1.0e-9)
	live_accumulator = maxf(0.0, live_accumulator - due * live_step_s)
	for tick in due:
		previous = live_snapshot
		var ok: bool = live_motor.step_control()
		live_snapshot = live_motor.snapshot()
		if not ok or live_snapshot.fault != 0:
			live_error = live_motor.get_error()
			if live_error.is_empty():
				live_error = "Native simulation stopped."
			previous = live_snapshot
			_draw_live()
			_error(live_error)
			return
	_draw_live()

func _draw_live() -> void:
	# Render between actual snapshots to smooth 80 ms controls without feeding
	# an interpolated position back to the simulator.
	var w := live_accumulator / live_step_s
	var spine := PackedVector3Array()
	for i in range(SPINE_POINTS):
		spine.append(previous.spine_m[i].lerp(live_snapshot.spine_m[i], w))
	_render_subject(previous.body_position_m.lerp(live_snapshot.body_position_m, w),
		previous.body_quaternion.normalized().slerp(live_snapshot.body_quaternion.normalized(), w),
		spine, previous.com_m.lerp(live_snapshot.com_m, w),
		lerpf(previous.time_s, live_snapshot.time_s, w), live_snapshot.rolling_speed_mm_s)
	if live_snapshot.has("choice_probabilities"):
		thinking.show_policy(live_snapshot.choice_probabilities, live_snapshot.last_choice)
	thinking_box.visible = live_snapshot.has("choice_probabilities")
	bank_clock.text = "%s with no bank touch" % _long_time(live_snapshot.time_s)
	bank_graph.visible = true
	_place_bank_graph()
	if live_snapshot.has("bank_distance_mm"):
		bank_graph.add(live_snapshot.time_s, live_snapshot.bank_distance_mm / 10.0, live_snapshot.get("clearance_mm"))
	%Info.text = "%s\nChooser · %s\nMotor · %s\n%d pond cells visited\n%.0f mm below surface" % [
		live_policy_heading, live_chooser_label, live_motor_label, live_snapshot.visited_cells, -1000.0 * live_snapshot.com_m.y]

func _draw_recording() -> void:
	thinking_box.visible = false
	bank_graph.visible = false
	timeline.set_value_no_signal(elapsed)
	var frame := recorded.frame(elapsed)
	_render_subject(frame.body_position_m, frame.body_quaternion, frame.spine_m, frame.com_m,
		elapsed, frame.rolling_speed_mm_s)

func _time_label(seconds: float) -> String:
	var s := floori(seconds + 0.0001)
	return "%02d:%02d" % [s / 60, s % 60]

func _render_subject(pos: Vector3, rotation: Quaternion, spine: PackedVector3Array,
		com: Vector3, time: float, speed: float) -> void:
	head.show()
	tail_view.show()
	head.position = pos / METRES_PER_UNIT
	head.quaternion = rotation
	for i in range(spine.size()):
		spine[i] /= METRES_PER_UNIT
	_draw_tail(spine, rotation)
	# Track the body's center of mass so tail beats do not shake the camera.
	follow_center = com / METRES_PER_UNIT
	creature_marker.position = follow_center
	locator.locate(com, time)
	route_depth = com.y
	_draw_route()
	%Clock.text = _time_label(time)
	if reviewing:
		%Clock.text += " / " + _time_label(recorded.duration)
	%Speed.text = "%.1f mm/s" % speed
	_place_camera()

func _toggle_controls() -> void:
	sidebar.visible = not sidebar.visible
	_place_bank_graph()
	%ShowControls.visible = not sidebar.visible
	if sidebar.visible:
		sidebar.scroll_vertical = 0
		play.grab_focus()
	_fit_camera()

func _fit_camera() -> void:
	var window := get_viewport().get_visible_rect().size
	var compact := window.x < 530.0 or window.y < 500
	sidebar.offset_left = 8.0 if compact else 16.0
	sidebar.offset_top = sidebar.offset_left
	sidebar.offset_bottom = -sidebar.offset_left
	sidebar.offset_right = 174.0 if compact else 234.0
	%Title.add_theme_font_size_override("font_size", 17 if compact else 21)
	%Clock.add_theme_font_size_override("font_size", 12 if compact else 14)
	%Source.add_theme_font_size_override("font_size", 12 if compact else 14)
	locator.custom_minimum_size.y = 100.0 if compact else 140.0
	_place_bank_graph()
	var aspect := maxf(100.0, window.x - _gutter()) / maxf(1.0, window.y)
	var radii := habitat.water_radii_m / METRES_PER_UNIT
	var old_close := close_span
	var old_pond := pond_span
	close_span = maxf(19.0, 16.0 / aspect)
	pond_span = maxf(radii.x * 2.24 / aspect, radii.y * 1.92)
	if is_equal_approx(zoom_span, old_pond):
		zoom_span = pond_span
	elif is_equal_approx(zoom_span, old_close):
		zoom_span = close_span
	_zoom_by(1.0)

func _gutter() -> float:
	return sidebar.offset_right + 10.0 if sidebar.visible else 0.0

func _place_camera() -> void:
	var extent := get_viewport().get_visible_rect().size
	var target := follow_center
	# Keep the swimmer on screen at intermediate zoom levels near the bank.
	var ratio := clampf((extent.x - _gutter()) / maxf(1.0, extent.y), 0.1, 10.0)
	var available := Vector2(zoom_span * ratio, zoom_span) * 0.46
	var overview := smoothstep(close_span, pond_span, zoom_span)
	target.x -= clampf(target.x * overview, -available.x + 3.5, available.x - 3.5)
	target.z -= clampf(target.z * overview, -available.y + 3.5, available.y - 3.5)
	camera.position = target + Vector3(0, 1.4, 1).normalized() * maxf(30.0, zoom_span * 2.0)
	camera.look_at(target)
	camera.size = zoom_span
	camera.h_offset = -_gutter() * 0.5 / maxf(extent.y, 1.0) * zoom_span
	showing_pond = zoom_span >= pond_span * 0.75
	pond_view.text = "Follow" if showing_pond else "Full pond"
	creature_marker.visible = head.visible and zoom_span >= maxf(72.0, close_span * 1.8)
	creature_marker.scale = Vector3.ONE * maxf(10.0, 60.0 * zoom_span / maxf(extent.y, 1.0))

func _toggle_pond_view() -> void:
	var size := get_viewport().get_visible_rect().size
	if not showing_pond and sidebar.visible and size.x < 540 and size.y > size.x:
		# Give a portrait overview the entire screen. Controls remain one tap away.
		_toggle_controls()
	zoom_span = close_span if showing_pond else pond_span
	_zoom_by(1.0)

func _zoom_by(factor: float) -> void:
	if not is_finite(factor) or factor <= 0.0:
		return
	var minimum := close_span * 0.68
	zoom_span = clampf(zoom_span * factor, minimum, pond_span)
	zoom_in.disabled = zoom_span <= minimum + 0.001
	zoom_out.disabled = zoom_span >= pond_span - 0.001
	_place_camera()

func _unhandled_key_input(event: InputEvent) -> void:
	if not event is InputEventKey or not event.pressed or event.echo:
		return
	match event.keycode:
		KEY_PLUS, KEY_EQUAL, KEY_KP_ADD: _zoom_by(1.0 / ZOOM_STEP)
		KEY_MINUS, KEY_KP_SUBTRACT: _zoom_by(ZOOM_STEP)
		KEY_P, KEY_SPACE: _toggle_play()
		KEY_V: _toggle_pond_view()
		KEY_H: _toggle_controls()
		KEY_R: _restart()
		KEY_T: %ShowPath.button_pressed = not %ShowPath.button_pressed
		_: return
	get_viewport().set_input_as_handled()

func _unhandled_input(event: InputEvent) -> void:
	var factor := 0.0
	if event is InputEventMouseButton and event.pressed:
		if event.button_index == MOUSE_BUTTON_WHEEL_UP:
			factor = 1.0 / ZOOM_STEP
		elif event.button_index == MOUSE_BUTTON_WHEEL_DOWN:
			factor = ZOOM_STEP
	elif event is InputEventMagnifyGesture and event.factor > 0.0:
		# Godot 4.4's injected gesture path delivers an identical transformed copy.
		# Coalesce identical packets within a frame without throttling other inputs.
		var frame := Engine.get_process_frames()
		if frame == last_pinch_frame and event.factor == last_pinch_factor and event.position == last_pinch_position:
			return
		last_pinch_frame = frame
		last_pinch_factor = event.factor
		last_pinch_position = event.position
		factor = 1.0 / event.factor
	if factor == 0.0:
		return
	if sidebar.visible and sidebar.get_global_rect().has_point(event.position):
		return
	_zoom_by(factor)
	get_viewport().set_input_as_handled()

func _build_world() -> void:
	var world := WorldEnvironment.new()
	world.environment = Environment.new()
	world.environment.background_mode = Environment.BG_COLOR
	world.environment.background_color = Color("5c7043")
	world.environment.ambient_light_source = Environment.AMBIENT_SOURCE_COLOR
	world.environment.ambient_light_color = Color("d8f2e5")
	world.environment.ambient_light_energy = 0.66
	add_child(world)
	var light := DirectionalLight3D.new()
	light.rotation_degrees = Vector3(-54, -34, 0)
	light.light_color = Color("fff5d8")
	light.light_energy = 0.95
	add_child(light)

	add_child(habitat)
	if not habitat.build(METRES_PER_UNIT):
		pond_view.disabled = true
		world.environment.background_color = Color("204843")
		push_warning("The pond geometry could not be loaded.")

	add_child(head)
	_sphere(head, Vector3.ZERO, Vector3(1, 0.64, 0.8), Color("87cbb0"))
	for side in [-1.0, 1.0]:
		_sphere(head, Vector3(0.66, 0.24, side * 0.53), Vector3(0.155, 0.153, 0.13), Color("173d3d"))
		_sphere(head, Vector3(0.72, 0.31, side * 0.592), Vector3.ONE * 0.043, Color("e0f4df"))
	tail_view.mesh = tail
	var skin := StandardMaterial3D.new()
	skin.albedo_color = Color("70bd9f")
	skin.roughness = 0.61
	skin.cull_mode = BaseMaterial3D.CULL_DISABLED
	tail_view.material_override = skin
	add_child(tail_view)
	locator.configure(habitat)
	var marker := StandardMaterial3D.new()
	marker.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
	marker.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
	marker.no_depth_test = true
	marker.albedo_color = Color("ffe197")
	creature_marker.material_override = marker
	creature_marker.mesh = _marker_mesh()
	add_child(creature_marker)
	var line := StandardMaterial3D.new()
	line.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
	line.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
	line.no_depth_test = true
	line.albedo_color = Color(1.0, 0.88, 0.59, 0.8)
	route_view.material_override = line
	route_view.mesh = route
	add_child(route_view)
	head.hide()
	tail_view.hide()
	creature_marker.hide()

func _style_button(button: Button) -> void:
	var primary := button == play
	for state in ["normal", "hover", "pressed", "focus", "disabled"]:
		var surface := StyleBoxFlat.new()
		surface.set_corner_radius_all(9)
		surface.content_margin_left = 10.0
		surface.content_margin_right = 10.0
		match state:
			"normal": surface.bg_color = UI_ACCENT if primary else UI_SURFACE
			"hover": surface.bg_color = Color("c9efdd") if primary else Color("285e50")
			"pressed": surface.bg_color = Color("8dc7ac") if primary else Color("316e60")
			"disabled": surface.bg_color = Color("243f36")
			"focus":
				surface.draw_center = false
				surface.set_border_width_all(2)
				surface.border_color = Color("ffe197")
				surface.set_expand_margin_all(2)
		button.add_theme_stylebox_override(state, surface)
	var text_color := Color("173e35") if primary else UI_TEXT
	button.add_theme_color_override("font_color", text_color)
	button.add_theme_color_override("font_focus_color", text_color)
	button.add_theme_color_override("font_hover_color", text_color)
	button.add_theme_color_override("font_pressed_color", text_color)
	button.add_theme_color_override("font_hover_pressed_color", text_color)
	button.add_theme_color_override("font_disabled_color", Color("9eb5a7"))

func _style_timeline() -> void:
	for part in ["slider", "grabber_area", "grabber_area_highlight"]:
		var track := StyleBoxFlat.new()
		track.set_corner_radius_all(3)
		track.content_margin_top = 3.0
		track.content_margin_bottom = 3.0
		track.bg_color = Color("507e77") if part == "slider" else UI_ACCENT
		timeline.add_theme_stylebox_override(part, track)
	var dot := Gradient.new()
	dot.offsets = PackedFloat32Array([0.0, 0.72, 0.88, 1.0])
	dot.colors = PackedColorArray([UI_ACCENT, UI_ACCENT, Color("a6ebce00"), Color("a6ebce00")])
	var thumb := GradientTexture2D.new()
	thumb.gradient = dot
	thumb.width = 19
	thumb.height = 19
	thumb.fill = GradientTexture2D.FILL_RADIAL
	thumb.fill_from = Vector2(0.5, 0.5)
	thumb.fill_to = Vector2(0.5, 1.0)
	timeline.add_theme_icon_override("grabber", thumb)
	timeline.add_theme_icon_override("grabber_highlight", thumb)
	var focus := StyleBoxFlat.new()
	focus.set_corner_radius_all(5)
	focus.draw_center = false
	focus.set_border_width_all(2)
	focus.border_color = UI_ACCENT
	timeline.add_theme_stylebox_override("focus", focus)

func _sphere(parent: Node3D, at: Vector3, dimensions: Vector3, color: Color) -> void:
	var shape := SphereMesh.new()
	shape.radius = 1.0
	shape.height = 2.0
	shape.radial_segments = 32
	shape.rings = 16
	var model := MeshInstance3D.new()
	model.mesh = shape
	var material := StandardMaterial3D.new()
	material.albedo_color = color
	material.roughness = 0.53
	model.material_override = material
	parent.add_child(model)
	model.position = at
	model.scale = dimensions

func _marker_mesh() -> ImmediateMesh:
	var marker := ImmediateMesh.new()
	marker.surface_begin(Mesh.PRIMITIVE_LINE_STRIP)
	for i in range(33):
		var angle := TAU * i / 32.0
		marker.surface_add_vertex(Vector3(cos(angle), 0, sin(angle)) * 0.23)
	marker.surface_end()
	return marker

func _draw_tail(spine: PackedVector3Array, rotation: Quaternion) -> void:
	var centerline := PackedVector3Array()
	for i in range(SPINE_POINTS - 1):
		for j in range(SAMPLES_PER_SPAN):
			var fraction := float(j) / float(SAMPLES_PER_SPAN)
			centerline.append(spine[i].cubic_interpolate(
				spine[i + 1], spine[maxi(0, i - 1)], spine[mini(SPINE_POINTS - 1, i + 2)], fraction
			))
	centerline.append(spine[-1])

	var rings := PackedVector3Array()
	var normals := PackedVector3Array()
	for i in range(centerline.size()):
		var axis := (centerline[mini(i + 1, centerline.size() - 1)] - centerline[maxi(i - 1, 0)]).normalized()
		if axis.is_zero_approx():
			axis = rotation * Vector3.LEFT
		var across := axis.cross(rotation * Vector3.UP)
		if across.length_squared() < 0.00001:
			across = axis.cross(rotation * Vector3.RIGHT)
		across = across.normalized()
		var up := across.cross(axis)
		var fraction := float(i) / float(centerline.size() - 1)
		var half_width := lerpf(0.15, 0.015, fraction)
		var half_height := lerpf(0.15, 0.025, fraction) + 0.29 * sin(PI * fraction)
		for j in range(RING_SIDES):
			var angle := TAU * float(j) / float(RING_SIDES)
			var lateral := across * cos(angle)
			var vertical := up * sin(angle)
			rings.append(centerline[i] + lateral * half_width + vertical * half_height)
			normals.append((lateral / half_width + vertical / half_height).normalized())

	tail.clear_surfaces()
	tail.surface_begin(Mesh.PRIMITIVE_TRIANGLES)
	for i in range(centerline.size() - 1):
		for j in range(RING_SIDES):
			var a := i * RING_SIDES + j
			var b := i * RING_SIDES + (j + 1) % RING_SIDES
			var c := a + RING_SIDES
			var d := b + RING_SIDES
			for index in [a, b, c, b, d, c]:
				tail.surface_set_normal(normals[index])
				tail.surface_add_vertex(rings[index])
	tail.surface_end()

func _show_path(shown: bool) -> void:
	%ShowPath.text = "Path shown" if shown else "Path hidden"
	route_view.visible = shown
	locator.show_trail = shown
	route_sample = NAN
	_draw_route()

# The minimap's trail, drawn on the pond at the swimmer's depth. Rebuilt only
# when the trail gains a point (every 0.4 s of swimming).
func _draw_route() -> void:
	if not route_view.visible or locator.last_sample == route_sample:
		return
	route_sample = locator.last_sample
	route.clear_surfaces()
	if locator.trail.size() < 2:
		return
	route.surface_begin(Mesh.PRIMITIVE_LINE_STRIP)
	for point in locator.trail:
		route.surface_add_vertex(Vector3(point.x, route_depth, point.y) / METRES_PER_UNIT)
	route.surface_end()

# Live "mind" readouts under the map: what the chooser is weighing, and how long it
# has swum without touching the bank. Built here so more charts can be added below.
func _build_mind_panel() -> void:
	thinking_box = VBoxContainer.new()
	thinking_box.add_theme_constant_override("separation", 4)
	var caption := Label.new()
	caption.text = "What it's choosing"
	caption.add_theme_font_size_override("font_size", 13)
	caption.add_theme_color_override("font_color", Color("cfeee2"))
	thinking_box.add_child(caption)
	thinking = ThinkingBars.new()
	thinking.custom_minimum_size = Vector2(0, 58)
	thinking_box.add_child(thinking)
	bank_clock = Label.new()
	bank_clock.add_theme_font_size_override("font_size", 13)
	bank_clock.add_theme_color_override("font_color", Color("cfeee2"))
	bank_clock.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	thinking_box.add_child(bank_clock)
	var column := %Speed.get_parent()
	column.add_child(thinking_box)
	column.move_child(thinking_box, %Speed.get_index() + 1)
	var coverage := Button.new()
	coverage.toggle_mode = true
	coverage.custom_minimum_size = Vector2(0, 44)
	coverage.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	coverage.text = "Show coverage"
	coverage.tooltip_text = "Shade every patch of the pond it has swum through"
	_style_button(coverage)
	coverage.toggled.connect(func(on: bool):
		locator.show_heat = on
		coverage.text = "Hide coverage" if on else "Show coverage"
		locator.queue_redraw())
	%Options.add_child(coverage)
	%Options.move_child(coverage, %ShowPath.get_index() + 1)
	bank_graph = BankGraph.new()
	bank_graph.mouse_filter = Control.MOUSE_FILTER_IGNORE
	sidebar.get_parent().add_child(bank_graph)
	_place_bank_graph()

# The graph runs along the bottom, beside the controls (full width when they are hidden).
func _place_bank_graph() -> void:
	if bank_graph == null:
		return
	bank_graph.anchor_left = 0.0
	bank_graph.anchor_right = 1.0
	bank_graph.anchor_top = 1.0
	bank_graph.anchor_bottom = 1.0
	var margin := sidebar.offset_left
	bank_graph.offset_left = (sidebar.get_global_rect().end.x + margin) if sidebar.visible else margin
	bank_graph.offset_right = -margin
	bank_graph.offset_bottom = -margin
	bank_graph.offset_top = -margin - 96.0

func _shore_distance_m(p: Vector2) -> float:
	var o := locator.outline
	var best := INF
	for i in range(o.size() - 1):
		var a: Vector2 = o[i]
		var ab: Vector2 = o[i + 1] - a
		var t := clampf((p - a).dot(ab) / maxf(ab.length_squared(), 1e-12), 0.0, 1.0)
		best = minf(best, p.distance_to(a + ab * t))
	return best

func _long_time(seconds: float) -> String:
	var s := floori(seconds + 0.0001)
	return "%d:%02d:%02d" % [s / 3600, (s / 60) % 60, s % 60]

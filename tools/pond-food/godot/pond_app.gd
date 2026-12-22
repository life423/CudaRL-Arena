extends "res://flexible_tail_preview.gd"
## Tadpole Pond: one app, two modes.
##
## Swim: the newest swimming chooser on its own (no food circuit), with its
## choice bars and swimming measures in the bottom graph.
## Feed: click the water to drop food pellets. A native CUDA learner
## (food_live_train.exe) practises in copies of this pond with pellets like these
## and publishes new food-circuit weights, which are swapped into the creature.
## In both modes all movement comes from the chooser and the frozen motor.

const ProgressGraph := preload("res://progress_graph.gd")
const MAX_PELLETS := 8
const SURFACE_Y_M := -0.004 # a dropped pellet starts just under the surface, then sinks (natively, 2.5 mm/s)
const PELLET_RADIUS_UNITS := 0.2 # 2 mm, the native pellet size (1 unit = 1 cm); the head is 11 mm
const LEARNER_DIR := "res://food_learner/"
const RUN_DIR := "res://food_learner/run/"
const SESSIONS_DIR := "res://food_learner/sessions/" # every earlier session's food brain, kept
const RUN_FILES := ["state.bin", "actor-live.bin", "status.json", "progress.csv"]
const SETTINGS_PATH := "user://tadpole_pond.cfg"
const MUTED := Color("9cc9bb")
const WARM := Color("ffe197")
const TRAILS := [["Off", 0.0], ["30 s", 30.0], ["2 min", 120.0], ["Full", INF]]
const LIVE_RATE_WINDOW_S := 600.0 # Live pond: pellets per hour over the last 10 minutes watched
enum Mode { SWIM, FEED }

var mode := Mode.FEED
var pellets: Array = [] # {id, pos_m: Vector3 (where it is now), rest_y: float (where it stops sinking), node, dropped_s}
var next_pellet_id := 1
var pellet_material := StandardMaterial3D.new()
var learner_pid := -1
var learning_enabled := true
var policy_version := 0
var last_actor_time := 0
var last_publish_ms := -100000
var poll_s := 0.0
var situation_s := 0.0
var status: Dictionary = {}
var last_round := -1
var base_chooser := ""
var trail_s := 120.0
var graph_view := 1 # Feed: 0 Live pond, 1 Practice
var session_s := 0.0 # simulated seconds watched, survives Restart
var last_time_s := 0.0
var toast_s := 0.0

# Practice curve: one point per learning round (policy update).
var practice_x := PackedFloat32Array()
var practice_rate := PackedFloat32Array()
var practice_reach := PackedFloat32Array()
# Live pond: a point every 2 s watched in Feed (eating rate over the last ten
# minutes, and time to food: the current wait while a pellet waits, else the last bite's).
var live_x := PackedFloat32Array()
var live_rate := PackedFloat32Array()
var live_reach := PackedFloat32Array()
var eaten_at_s := PackedFloat32Array()
var last_reach_s := 0.0
# Swim: distance to the bank and speed every 2 s of swimming.
var swim_x := PackedFloat32Array()
var swim_bank := PackedFloat32Array()
var swim_speed := PackedFloat32Array()

var graph: PanelContainer
var mode_buttons: Array[Button] = []
var view_buttons: Array[Button] = []
var feed_box: VBoxContainer
var swim_box: VBoxContainer
var learn_toggle: CheckButton
var stat_values := {} # row name -> value Label
var details_box: VBoxContainer
var details_text: Label
var overlay: Label
var forget_dialog: ConfirmationDialog
var continue_button: Button
var previous_session := "" # the session "Continue my creature" brings back
var trail_select: OptionButton

func _ready() -> void:
	pellet_material.albedo_color = Color("e39a3b")
	pellet_material.emission_enabled = true
	pellet_material.emission = Color("7a4510")
	pellet_material.roughness = 0.6
	_load_settings()
	super._ready()
	_build_layout()
	_build_graph()
	_build_overlay()
	DirAccess.make_dir_recursive_absolute(ProjectSettings.globalize_path(RUN_DIR))
	_remove_file(RUN_DIR + "stop")
	# Each launch starts fresh from the plain swimmer; the last session is kept and
	# Settings > Continue my creature brings it back.
	previous_session = _archive_run()
	if previous_session.is_empty():
		previous_session = _latest_session()
	_update_continue()
	_set_trail(trail_s)
	_set_mode(mode, true)
	_fit_camera()

func _load_live() -> void:
	if not ClassDB.class_exists(&"FlexibleTailLive"):
		GDExtensionManager.load_extension("res://addons/flexible_tail_live/flexible_tail_live.gdextension")
	if not ClassDB.class_exists(&"FlexibleTailLive"):
		live_error = "Live simulator unavailable."
		return
	var manifest: Variant = JSON.parse_string(FileAccess.get_file_as_string(LIVE_DATA + "exploration-deployment.json"))
	if not manifest is Dictionary or manifest.get("food_base_chooser_file", "").is_empty():
		live_error = "The app manifest is missing or invalid."
		return
	live_chooser_label = manifest.get("active_chooser_label", "installed")
	live_motor_label = manifest.get("active_motor_label", "88")
	live_policy_heading = "Live swimmer"
	var dir := ProjectSettings.globalize_path(LIVE_DATA)
	base_chooser = dir + manifest.food_base_chooser_file
	live_motor = ClassDB.instantiate(&"FlexibleTailLive")
	if not live_motor.load_food(dir + "fitted-gait.bin", dir + manifest.get("active_motor_file", "exploration-motor-88.bin"),
			base_chooser, dir + "straight-evaluation-starts.bin"):
		live_error = live_motor.get_error()
		if live_error.is_empty():
			live_error = "Could not load the live swimmer."
		live_motor = null
		return
	live_snapshot = live_motor.snapshot()
	previous = live_snapshot
	live_step_s = live_snapshot.control_s
	was_playing = true

func _process(delta: float) -> void:
	super._process(delta)
	bank_graph.visible = false # its measures live in the bottom graph's Swim view
	if toast_s > 0.0:
		toast_s -= delta
		if toast_s <= 0.0:
			_show_overlay_hint()
	if live_motor == null or reviewing:
		return
	var t := float(live_snapshot.get("time_s", 0.0))
	if t >= last_time_s:
		session_s += t - last_time_s
	last_time_s = t
	if mode == Mode.FEED:
		_update_pellets()
	poll_s += delta
	situation_s += delta
	if poll_s >= 0.5:
		poll_s = 0.0
		_poll_learner()
		_refresh_graph()
	if situation_s >= 1.0:
		situation_s = 0.0
		_write_situation()
	_sample_swim()
	_sample_live()
	_update_stats()

func _restart() -> void:
	super._restart()
	if live_motor != null:
		_sync_pellets()

func _unhandled_input(event: InputEvent) -> void:
	if event is InputEventMouseButton and event.pressed and event.button_index == MOUSE_BUTTON_LEFT:
		var over_ui := (sidebar.visible and sidebar.get_global_rect().has_point(event.position)) \
			or (graph.get_global_rect().has_point(event.position))
		if not over_ui:
			if mode == Mode.FEED:
				_drop_pellet(event.position)
			else:
				_toast("Switch to Feed to drop food pellets")
			get_viewport().set_input_as_handled()
			return
	super._unhandled_input(event)

func _unhandled_key_input(event: InputEvent) -> void:
	if event is InputEventKey and event.pressed and not event.echo:
		match event.keycode:
			KEY_1:
				_set_mode(Mode.SWIM)
				get_viewport().set_input_as_handled()
				return
			KEY_2:
				_set_mode(Mode.FEED)
				get_viewport().set_input_as_handled()
				return
			KEY_M:
				_set_mode(Mode.FEED if mode == Mode.SWIM else Mode.SWIM)
				get_viewport().set_input_as_handled()
				return
	super._unhandled_key_input(event)

func _notification(what: int) -> void:
	if what == NOTIFICATION_WM_CLOSE_REQUEST or what == NOTIFICATION_PREDELETE:
		_stop_learner()
		_save_settings()

# ---- Modes ------------------------------------------------------------------------
func _set_mode(next: Mode, force := false) -> void:
	if next == mode and not force:
		return
	mode = next
	for i in mode_buttons.size():
		mode_buttons[i].set_pressed_no_signal(i == int(mode))
	var feeding := mode == Mode.FEED
	feed_box.visible = feeding
	swim_box.visible = not feeding
	if live_motor != null:
		if feeding:
			# The food circuit it has learned so far (or none yet).
			var saved := ProjectSettings.globalize_path(RUN_DIR + "actor-live.bin")
			var have := FileAccess.file_exists(saved) and FileAccess.file_exists(ProjectSettings.globalize_path(RUN_DIR + "state.bin"))
			policy_version = maxi(0, live_motor.reload_chooser(saved if have else base_chooser))
			last_actor_time = FileAccess.get_modified_time(saved) if have else 0
		else:
			# The swimmer on its own: no food circuit, no pellets.
			live_motor.reload_chooser(base_chooser)
			_clear_pellets()
	_configure_graph()
	_show_overlay_hint()
	_write_situation()
	_save_settings()

func _clear_pellets() -> void:
	for p in pellets:
		p.node.queue_free()
	pellets.clear()
	if live_motor != null:
		_sync_pellets()

# ---- Pellets ------------------------------------------------------------------------
func _drop_pellet(screen: Vector2) -> void:
	if live_motor == null or live_snapshot.is_empty():
		return
	if pellets.size() >= MAX_PELLETS:
		_toast("That's plenty of food for now (%d pellets)" % MAX_PELLETS)
		return
	var origin := camera.project_ray_origin(screen)
	var normal := camera.project_ray_normal(screen)
	if absf(normal.y) < 1.0e-4:
		return
	var t := -origin.y / normal.y # the water surface is y = 0
	var at := (origin + normal * t) * METRES_PER_UNIT
	if not live_motor.can_place_pellet(at.x, at.z):
		_toast("Drop pellets in open water, away from the bank")
		return
	var node := MeshInstance3D.new()
	var shape := SphereMesh.new()
	shape.radius = PELLET_RADIUS_UNITS
	shape.height = PELLET_RADIUS_UNITS * 2.0
	node.mesh = shape
	node.material_override = pellet_material.duplicate()
	var start := Vector3(at.x, SURFACE_Y_M, at.z)
	node.position = start / METRES_PER_UNIT
	add_child(node)
	# Each pellet sinks to its own resting depth, anywhere from near the surface to the bed.
	var rest_y: float = live_motor.pellet_rest_depth(at.x, at.z, randf())
	pellets.append({"id": next_pellet_id, "pos_m": start, "rest_y": rest_y, "node": node, "dropped_s": session_s})
	next_pellet_id += 1
	_sync_pellets()
	_show_overlay_hint()
	if learning_enabled:
		_start_learner()
	_write_situation()

func _update_pellets() -> void:
	var grow := clampf(zoom_span / 60.0, 1.0, 2.0) # true size up close, at most 2x in the whole-pond view
	var where: Dictionary = {} # where the native pond has sunk each pellet to
	var ids_now: PackedInt32Array = live_snapshot.get("pellet_ids", PackedInt32Array())
	var pos_now: PackedVector3Array = live_snapshot.get("pellet_positions", PackedVector3Array())
	for k in mini(ids_now.size(), pos_now.size()):
		where[ids_now[k]] = pos_now[k]
	for p in pellets:
		p.node.scale = Vector3.ONE * grow
		if where.has(p.id):
			p.pos_m = where[p.id]
		p.node.position = p.pos_m / METRES_PER_UNIT
		# Deeper pellets look dimmer, so depth reads from above.
		var deep := clampf(-p.pos_m.y / 0.10, 0.0, 1.0)
		p.node.material_override.albedo_color = Color("e39a3b").lerp(Color("6b4a2a"), deep)
		p.node.material_override.emission_energy_multiplier = lerpf(1.0, 0.25, deep)
	var eaten: PackedInt32Array = live_motor.take_eaten()
	if eaten.is_empty():
		return
	for id in eaten:
		for i in range(pellets.size() - 1, -1, -1):
			if pellets[i].id == id:
				_record_live_bite(session_s - pellets[i].dropped_s)
				pellets[i].node.queue_free()
				pellets.remove_at(i)
	_sync_pellets()
	_write_situation()
	_show_overlay_hint()

func _sync_pellets() -> void:
	var positions := PackedVector3Array()
	var ids := PackedInt32Array()
	var rests := PackedFloat32Array()
	for p in pellets:
		positions.append(p.pos_m)
		ids.append(p.id)
		rests.append(p.rest_y)
	live_motor.set_pellets(positions, ids, rests)

# Live pond curve: each bite adds its time to food and the eating rate over the
# last ten minutes watched.
func _record_live_bite(reach_s: float) -> void:
	eaten_at_s.append(session_s)
	last_reach_s = reach_s
	_sample_live(true)

func _sample_live(force := false) -> void:
	if mode != Mode.FEED:
		return
	if not force and not live_x.is_empty() and session_s - live_x[live_x.size() - 1] < 2.0:
		return
	var since := maxf(0.0, session_s - LIVE_RATE_WINDOW_S)
	var recent := 0
	for t in eaten_at_s:
		if t >= since:
			recent += 1
	var span_h := maxf(minf(session_s, LIVE_RATE_WINDOW_S), 60.0) / 3600.0
	live_x.append(session_s)
	live_rate.append(recent / span_h)
	live_reach.append(_longest_wait() if not pellets.is_empty() else last_reach_s)

func _longest_wait() -> float:
	var wait := 0.0
	for p in pellets:
		wait = maxf(wait, session_s - p.dropped_s)
	return wait

# ---- Live learner ---------------------------------------------------------------------
func _learner_args(resume: bool) -> PackedStringArray:
	var data := ProjectSettings.globalize_path(LIVE_DATA)
	var learner := ProjectSettings.globalize_path(LEARNER_DIR)
	var run := ProjectSettings.globalize_path(RUN_DIR)
	var manifest: Dictionary = JSON.parse_string(FileAccess.get_file_as_string(LIVE_DATA + "exploration-deployment.json"))
	var args := PackedStringArray([data + "fitted-gait.bin", data + manifest.get("active_motor_file", "exploration-motor-88.bin"),
		learner + "starts-72.bin", learner + "starts-75.bin", data + "straight-evaluation-starts.bin", run.trim_suffix("/"),
		"--live", run.trim_suffix("/")])
	if resume:
		args.append_array(["--resume", run + "state.bin"])
	else:
		args.append_array(["--base-state", learner + "base-state.bin", "--danger-base", learner + "danger-base.bin"])
	return args

func _start_learner() -> void:
	if learner_pid > 0 and OS.is_process_running(learner_pid):
		return
	_remove_file(RUN_DIR + "stop")
	_write_situation()
	var resume := FileAccess.file_exists(ProjectSettings.globalize_path(RUN_DIR + "state.bin"))
	var exe := ProjectSettings.globalize_path(LEARNER_DIR + "food_live_train.exe")
	learner_pid = OS.create_process(exe, _learner_args(resume), false)
	if learner_pid <= 0:
		_toast("Could not start the GPU learner")

func _stop_learner() -> void:
	if learner_pid > 0 and OS.is_process_running(learner_pid):
		var f := FileAccess.open(RUN_DIR + "stop", FileAccess.WRITE)
		if f:
			f.store_string("stop\n")
			f.close()

func _write_situation() -> void:
	if live_snapshot.is_empty():
		return
	var lines := PackedStringArray()
	var learn := learning_enabled and mode == Mode.FEED and not pellets.is_empty()
	lines.append("learn %d" % (1 if learn else 0))
	var com: Vector3 = live_snapshot.com_m
	var h: Vector3 = live_snapshot.heading
	lines.append("creature %.6f %.6f %.6f %.6f" % [com.x, com.y, com.z, atan2(-h.z, h.x)])
	for p in pellets:
		lines.append("pellet %.6f %.6f %.6f %.6f" % [p.pos_m.x, p.pos_m.y, p.pos_m.z, p.rest_y])
	lines.append("end")
	var path := ProjectSettings.globalize_path(RUN_DIR + "situation.txt")
	var f := FileAccess.open(path + ".tmp", FileAccess.WRITE)
	if f == null:
		return
	f.store_string("\n".join(lines) + "\n")
	f.close()
	DirAccess.rename_absolute(path + ".tmp", path)

func _poll_learner() -> void:
	if mode == Mode.FEED:
		var actor := ProjectSettings.globalize_path(RUN_DIR + "actor-live.bin")
		if FileAccess.file_exists(actor):
			var modified := FileAccess.get_modified_time(actor)
			if modified != last_actor_time:
				last_actor_time = modified
				var v: int = live_motor.reload_chooser(actor)
				if v >= 0 and v != policy_version:
					policy_version = v
					last_publish_ms = Time.get_ticks_msec()
	var text := FileAccess.get_file_as_string(RUN_DIR + "status.json")
	var parsed: Variant = JSON.parse_string(text) if not text.is_empty() else null
	if parsed is Dictionary:
		status = parsed
		var r: int = status.get("round", 0)
		if r != last_round:
			last_round = r
			var reach: float = status.get("mean_reach_s", 0.0)
			if reach <= 0.0: # no bite this round: carry the last time to food
				reach = practice_reach[practice_reach.size() - 1] if not practice_reach.is_empty() else NAN
			if not is_nan(reach):
				practice_x.append(r)
				practice_rate.append(status.get("pellets_per_practice_hour", 0.0))
				practice_reach.append(reach)

# Earlier practice rounds of the saved food circuit, from the learner's log.
func _load_practice_history() -> void:
	var f := FileAccess.open(RUN_DIR + "progress.csv", FileAccess.READ)
	if f == null:
		return
	var reach := NAN
	while not f.eof_reached():
		var cells := f.get_csv_line()
		if cells.size() < 9 or not cells[0].is_valid_int():
			continue
		if float(cells[8]) > 0.0:
			reach = float(cells[8])
		if is_nan(reach):
			continue
		practice_x.append(float(cells[0]))
		practice_rate.append(float(cells[7]))
		practice_reach.append(reach)
		last_round = int(cells[0])

func _toggle_learning(on: bool) -> void:
	learning_enabled = on
	if on and not pellets.is_empty() and mode == Mode.FEED:
		_start_learner()
	_write_situation()
	_save_settings()

# Start again from the plain swimmer. This session is kept, not deleted.
func _forget() -> void:
	_halt_learner()
	var saved := _archive_run()
	if not saved.is_empty():
		previous_session = saved
	_load_run("Started fresh. Continue my creature brings the last one back")

# Bring back the last session's food brain and its practice history.
func _continue_creature() -> void:
	if previous_session.is_empty():
		return
	_halt_learner()
	var from := previous_session
	var saved := _archive_run() # this session is kept too, and becomes the one to go back to
	for file in RUN_FILES:
		var src := from.path_join(file)
		if FileAccess.file_exists(src):
			DirAccess.copy_absolute(src, ProjectSettings.globalize_path(RUN_DIR + file))
	previous_session = saved
	_load_run("Your creature is back, with what it learned before")

# Load whatever is in the run folder (nothing: the plain swimmer) and resume learning.
func _load_run(message: String) -> void:
	status = {}
	last_round = -1
	practice_x.clear()
	practice_rate.clear()
	practice_reach.clear()
	_load_practice_history()
	var actor := ProjectSettings.globalize_path(RUN_DIR + "actor-live.bin")
	var have := FileAccess.file_exists(actor) and FileAccess.file_exists(ProjectSettings.globalize_path(RUN_DIR + "state.bin"))
	if mode == Mode.FEED:
		policy_version = maxi(live_motor.reload_chooser(actor if have else base_chooser), 0)
	last_actor_time = FileAccess.get_modified_time(actor) if have else 0
	_update_continue()
	_refresh_graph()
	_toast(message)
	if learning_enabled and not pellets.is_empty() and mode == Mode.FEED:
		_start_learner()

func _halt_learner() -> void:
	_stop_learner()
	var waited := 0
	while learner_pid > 0 and OS.is_process_running(learner_pid) and waited < 200:
		OS.delay_msec(50)
		waited += 1
	if learner_pid > 0 and OS.is_process_running(learner_pid):
		OS.kill(learner_pid)
	learner_pid = -1

# Moves the run folder's learning into sessions/<time>/ and returns that folder
# ("" when there was nothing learned to keep).
func _archive_run() -> String:
	var run := ProjectSettings.globalize_path(RUN_DIR)
	if not FileAccess.file_exists(run.path_join("actor-live.bin")) and not FileAccess.file_exists(run.path_join("state.bin")):
		return ""
	var dest := ProjectSettings.globalize_path(SESSIONS_DIR).path_join(Time.get_datetime_string_from_system().replace(":", "-"))
	DirAccess.make_dir_recursive_absolute(dest)
	for file in RUN_FILES:
		if FileAccess.file_exists(run.path_join(file)):
			DirAccess.rename_absolute(run.path_join(file), dest.path_join(file))
	if FileAccess.file_exists(run.path_join("format.txt")):
		DirAccess.copy_absolute(run.path_join("format.txt"), dest.path_join("format.txt"))
	return dest

# The newest kept session this build can read (same learner format), or "".
func _latest_session() -> String:
	var root := ProjectSettings.globalize_path(SESSIONS_DIR)
	var names := DirAccess.get_directories_at(root)
	names.sort()
	for k in range(names.size() - 1, -1, -1):
		var dir := root.path_join(names[k])
		if _readable(dir):
			return dir
	return ""

func _readable(dir: String) -> bool:
	var mine := FileAccess.get_file_as_string(RUN_DIR + "format.txt").strip_edges()
	return FileAccess.file_exists(dir.path_join("state.bin")) and not mine.is_empty() \
		and FileAccess.get_file_as_string(dir.path_join("format.txt")).strip_edges() == mine

func _update_continue() -> void:
	if continue_button == null:
		return
	if not previous_session.is_empty() and not _readable(previous_session):
		previous_session = ""
	continue_button.disabled = previous_session.is_empty()
	continue_button.tooltip_text = "Bring back the food brain it had last time, with its practice history" \
		if not continue_button.disabled else "No earlier session saved yet"

func _remove_file(res_path: String) -> void:
	var path := ProjectSettings.globalize_path(res_path)
	if FileAccess.file_exists(path):
		DirAccess.remove_absolute(path)

# ---- Sidebar -------------------------------------------------------------------------
# Top to bottom: title and collapse; Swim | Feed; live clock; minimap and speed;
# the mode's stats; Pause, speed, Pond view | Follow, zoom; then Learning details,
# Recordings and Settings, each folded.
func _build_layout() -> void:
	var column: VBoxContainer = %Title.get_parent()
	column.add_theme_constant_override("separation", 5)
	%Title.text = "Tadpole Pond"
	# Title row with the collapse arrow.
	var header := HBoxContainer.new()
	column.add_child(header)
	column.move_child(header, %Title.get_index())
	_move(%Title, header)
	%Title.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	_move(%HideControls, header)
	%HideControls.text = "‹"
	%HideControls.tooltip_text = "Hide the controls (H)"
	%HideControls.custom_minimum_size = Vector2(44, 44)
	%HideControls.size_flags_horizontal = Control.SIZE_SHRINK_END
	%ShowControls.text = "›"
	%ShowControls.tooltip_text = "Show the controls (H)"
	# Swim | Feed.
	var modes := HBoxContainer.new()
	modes.add_theme_constant_override("separation", 0)
	column.add_child(modes)
	column.move_child(modes, header.get_index() + 1)
	var group := ButtonGroup.new()
	var labels := ["Swim", "Feed"]
	var tips := ["Watch the newest swimmer on its own (1)", "Drop food pellets and watch it learn to catch them (2)"]
	for i in 2:
		var b := Button.new()
		b.text = labels[i]
		b.tooltip_text = tips[i]
		b.toggle_mode = true
		b.button_group = group
		b.size_flags_horizontal = Control.SIZE_EXPAND_FILL
		b.custom_minimum_size.y = 44
		b.add_theme_font_size_override("font_size", 15)
		_style_segment(b, i == 0, i == 1)
		b.pressed.connect(_set_mode.bind(i))
		modes.add_child(b)
		mode_buttons.append(b)
	%Source.text = "● LIVE"
	# Stats for each mode, under the minimap's speed.
	slot = %Speed.get_index() + 1
	var line_a := _divider()
	column.add_child(line_a)
	column.move_child(line_a, _next_slot())
	feed_box = VBoxContainer.new()
	feed_box.add_theme_constant_override("separation", 4)
	column.add_child(feed_box)
	column.move_child(feed_box, _next_slot())
	var learn_row := HBoxContainer.new()
	var learn_label := Label.new()
	learn_label.text = "Learning"
	learn_label.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	learn_label.add_theme_color_override("font_color", UI_TEXT)
	learn_label.add_theme_font_size_override("font_size", 15)
	learn_row.add_child(learn_label)
	learn_toggle = CheckButton.new()
	learn_toggle.button_pressed = learning_enabled
	learn_toggle.custom_minimum_size = Vector2(56, 44)
	learn_toggle.tooltip_text = "Practise in copies of this pond on the GPU and update how it chases food"
	learn_toggle.toggled.connect(_toggle_learning)
	learn_row.add_child(learn_toggle)
	feed_box.add_child(learn_row)
	feed_box.add_child(_stats(["Pellets eaten", "Pellets available", "Practice eaten", "Practice hours"]))
	swim_box = VBoxContainer.new()
	swim_box.add_theme_constant_override("separation", 4)
	column.add_child(swim_box)
	column.move_child(swim_box, _next_slot())
	swim_box.add_child(_stats(["Without a bank touch", "Pond cells visited", "Depth"]))
	# "What it's choosing" sits under the stats in both modes; its clock row is in the stats.
	column.move_child(thinking_box, _next_slot())
	bank_clock.hide()
	var line_b := _divider()
	column.add_child(line_b)
	column.move_child(line_b, _next_slot())
	# Controls: Pause and zoom; speed and Pond view | Follow.
	var play_row := HBoxContainer.new()
	play_row.add_theme_constant_override("separation", 6)
	column.add_child(play_row)
	column.move_child(play_row, _next_slot())
	_move(%Play, play_row)
	%Play.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	_move(%ZoomOut, play_row)
	_move(%ZoomIn, play_row)
	for b in [%ZoomOut, %ZoomIn]:
		b.size_flags_horizontal = Control.SIZE_SHRINK_BEGIN
		b.custom_minimum_size = Vector2(44, 44)
	var view_row := HBoxContainer.new()
	view_row.add_theme_constant_override("separation", 6)
	column.add_child(view_row)
	column.move_child(view_row, _next_slot())
	_move(%Rate, view_row)
	%Rate.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	%Rate.custom_minimum_size.x = 0
	var segment := HBoxContainer.new()
	segment.add_theme_constant_override("separation", 0)
	view_row.add_child(segment)
	var view_group := ButtonGroup.new()
	for i in 2:
		var b := Button.new()
		b.text = ["Pond", "Follow"][i]
		b.tooltip_text = ["See the whole pond (V)", "Follow the creature up close (V)"][i]
		b.toggle_mode = true
		b.button_group = view_group
		b.custom_minimum_size.y = 44
		_style_segment(b, i == 0, i == 1)
		b.pressed.connect(func():
			if showing_pond != (i == 0):
				_toggle_pond_view())
		segment.add_child(b)
		view_buttons.append(b)
	%PondView.hide()
	%Zoom.hide()
	var line_c := _divider()
	column.add_child(line_c)
	column.move_child(line_c, _next_slot())
	# Folded sections.
	details_box = VBoxContainer.new()
	details_text = Label.new()
	details_text.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	details_text.add_theme_font_size_override("font_size", 12)
	details_text.add_theme_color_override("font_color", UI_TEXT)
	details_box.add_child(details_text)
	var details_fold := _fold("Learning details", details_box)
	column.add_child(details_fold)
	column.move_child(details_fold, _next_slot())
	column.add_child(details_box)
	column.move_child(details_box, _next_slot())
	_move(%Info, details_box)
	# Settings: the base Details/Options pair, relabelled.
	%Details.text = "▸  Settings"
	%Details.alignment = HORIZONTAL_ALIGNMENT_LEFT
	%Details.toggled.connect(func(open: bool): %Details.text = ("▾  Settings" if open else "▸  Settings"))
	column.move_child(%Details, _next_slot())
	column.move_child(%Options, _next_slot())
	%ShowPath.hide() # the trail setting below replaces it
	var trail_row := HBoxContainer.new()
	var trail_label := Label.new()
	trail_label.text = "Trail"
	trail_label.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	trail_label.add_theme_color_override("font_color", UI_TEXT)
	trail_row.add_child(trail_label)
	trail_select = OptionButton.new()
	trail_select.custom_minimum_size = Vector2(110, 44)
	for item in TRAILS:
		trail_select.add_item(item[0])
	trail_select.tooltip_text = "How much of its recent path to draw on the pond"
	trail_select.item_selected.connect(func(i: int): _set_trail(TRAILS[i][1]))
	_style_button(trail_select)
	trail_row.add_child(trail_select)
	%Options.add_child(trail_row)
	%Options.move_child(trail_row, 0)
	continue_button = Button.new()
	continue_button.text = "Continue my creature"
	continue_button.custom_minimum_size.y = 44
	_style_button(continue_button)
	continue_button.pressed.connect(_continue_creature)
	%Options.add_child(continue_button)
	var forget := Button.new()
	forget.text = "Start fresh…"
	forget.tooltip_text = "Go back to the plain swimmer; this session is kept"
	forget.custom_minimum_size.y = 44
	_style_button(forget)
	forget.pressed.connect(func(): forget_dialog.popup_centered())
	%Options.add_child(forget)
	# Recordings of earlier swims, under Settings.
	_move(%SwitchMode, %Options)
	_move(%Replay, %Options)
	forget_dialog = ConfirmationDialog.new()
	forget_dialog.title = "Start fresh?"
	forget_dialog.dialog_text = "It goes back to the plain swimmer and learns about food again.\nThis session is kept: Continue my creature brings it back."
	forget_dialog.ok_button_text = "Start fresh"
	forget_dialog.confirmed.connect(_forget)
	add_child(forget_dialog)

var slot := 0 # where _build_layout puts the next sidebar item
func _next_slot() -> int:
	slot += 1
	return slot - 1

func _stats(names: Array) -> GridContainer:
	var grid := GridContainer.new()
	grid.columns = 2
	grid.add_theme_constant_override("h_separation", 8)
	grid.add_theme_constant_override("v_separation", 3)
	for row in names:
		var name_label := Label.new()
		name_label.text = row
		name_label.size_flags_horizontal = Control.SIZE_EXPAND_FILL
		name_label.add_theme_font_size_override("font_size", 13)
		name_label.add_theme_color_override("font_color", MUTED)
		grid.add_child(name_label)
		var value := Label.new()
		value.text = "—"
		value.horizontal_alignment = HORIZONTAL_ALIGNMENT_RIGHT
		value.add_theme_font_size_override("font_size", 13)
		value.add_theme_color_override("font_color", UI_TEXT)
		grid.add_child(value)
		stat_values[row] = value
	return grid

func _divider() -> HSeparator:
	var line := HSeparator.new()
	var style := StyleBoxLine.new()
	style.color = Color(1, 1, 1, 0.1)
	style.thickness = 1
	line.add_theme_stylebox_override("separator", style)
	return line

func _fold(title: String, box: Control) -> Button:
	var b := Button.new()
	b.toggle_mode = true
	b.text = "▸  " + title
	b.alignment = HORIZONTAL_ALIGNMENT_LEFT
	b.custom_minimum_size.y = 44
	_style_button(b)
	box.visible = false
	b.toggled.connect(func(open: bool):
		box.visible = open
		b.text = ("▾  " if open else "▸  ") + title)
	return b

func _style_segment(b: Button, first: bool, last: bool) -> void:
	for state in ["normal", "hover", "pressed", "focus", "hover_pressed"]:
		var s := StyleBoxFlat.new()
		s.content_margin_left = 12
		s.content_margin_right = 12
		s.corner_radius_top_left = 9 if first else 0
		s.corner_radius_bottom_left = 9 if first else 0
		s.corner_radius_top_right = 9 if last else 0
		s.corner_radius_bottom_right = 9 if last else 0
		match state:
			"normal": s.bg_color = UI_SURFACE
			"hover": s.bg_color = Color("285e50")
			"pressed", "hover_pressed": s.bg_color = UI_ACCENT
			"focus":
				s.draw_center = false
				s.set_border_width_all(2)
				s.border_color = WARM
		b.add_theme_stylebox_override(state, s)
	b.add_theme_color_override("font_color", UI_TEXT)
	b.add_theme_color_override("font_hover_color", UI_TEXT)
	b.add_theme_color_override("font_focus_color", UI_TEXT)
	b.add_theme_color_override("font_pressed_color", Color("173e35"))
	b.add_theme_color_override("font_hover_pressed_color", Color("173e35"))

func _update_stats() -> void:
	var s := live_snapshot
	if mode == Mode.FEED:
		stat_values["Pellets eaten"].text = "%d" % s.get("pellets_eaten", 0)
		stat_values["Pellets available"].text = "%d" % pellets.size()
		stat_values["Practice eaten"].text = "%d" % status.get("eaten_total", 0) if not status.is_empty() else "—"
		stat_values["Practice hours"].text = "%.1f" % status.get("practice_hours_total", 0.0) if not status.is_empty() else "—"
	else:
		stat_values["Without a bank touch"].text = _long_time(s.get("time_s", 0.0))
		stat_values["Pond cells visited"].text = "%d" % s.get("visited_cells", 0)
		stat_values["Depth"].text = "%.0f mm" % (-1000.0 * s.com_m.y) if s.has("com_m") else "—"
	for i in view_buttons.size():
		view_buttons[i].set_pressed_no_signal(showing_pond == (i == 0))
	if details_box.visible:
		_update_details()

func _update_details() -> void:
	if mode == Mode.SWIM:
		details_text.text = "Swimming on its own: no food circuit, no learning."
		return
	var lines := PackedStringArray()
	var ago := (Time.get_ticks_msec() - last_publish_ms) / 1000.0
	lines.append("Policy v%d%s" % [policy_version, (" · updated %ds ago" % roundi(ago)) if ago < 600.0 else ""])
	var running := learner_pid > 0 and OS.is_process_running(learner_pid)
	if status.is_empty():
		lines.append("GPU learner: " + ("starting" if running else "waits for the first pellet"))
	else:
		lines.append("Native CUDA: %d practice copies of the pond, round %d" % [status.get("worlds", 0), status.get("round", 0)])
		lines.append("Last round: %.0f pellets per practice-hour, %.0f s to food, %d bank stops" % [
			status.get("pellets_per_practice_hour", 0.0), status.get("mean_reach_s", 0.0), status.get("bank_stops_round", 0)])
		if not running:
			lines.append("Learner paused")
	details_text.text = "\n".join(lines)

# ---- Bottom graph ---------------------------------------------------------------------
func _build_graph() -> void:
	graph = ProgressGraph.new()
	sidebar.get_parent().add_child(graph)
	graph.view_changed.connect(func(i: int):
		graph_view = i
		_refresh_graph())
	graph.collapsed_changed.connect(func(_on: bool): _place_bank_graph())

func _configure_graph() -> void:
	if graph == null:
		return
	if mode == Mode.FEED:
		graph_view = 1 if learning_enabled else 0
		graph.set_views(PackedStringArray(["Live pond", "Practice"]), graph_view,
			PackedStringArray(["Pellets eaten here, in the pond you are watching", "The GPU practice copies, one point per brain update"]))
	else:
		graph.set_views(PackedStringArray(), 0)
	_refresh_graph()
	_place_bank_graph()

func _refresh_graph() -> void:
	if graph == null:
		return
	if mode == Mode.SWIM:
		graph.configure("Swimming",
			{"name": "Distance to bank", "unit": " cm", "axis": "cm", "decimals": 0},
			{"name": "Speed", "unit": " mm/s", "axis": "mm/s", "decimals": 1},
			"Time watched", true, "Collecting…", 5)
		graph.set_data(swim_x, swim_bank, swim_speed)
	elif graph_view == 1:
		graph.configure("Learning progress",
			{"name": "Pellets per hour", "unit": "", "axis": "pellets / h", "decimals": 1},
			{"name": "Time to food", "unit": " s", "axis": "seconds", "decimals": 0, "lower_is_better": true},
			"Brain update (practice round)", false, "Practising on the GPU… each brain update adds a point" if learner_pid > 0 else ("Drop a pellet to start practice" if learning_enabled else "Learning is off"), 10)
		graph.set_data(practice_x, practice_rate, practice_reach)
	else:
		graph.configure("Learning progress",
			{"name": "Pellets per hour", "unit": "", "axis": "pellets / h", "decimals": 1},
			{"name": "Time to food", "unit": " s", "axis": "seconds", "decimals": 0, "lower_is_better": true},
			"Time watched in Feed", true, "Drop a pellet: the lines show how quickly it finds food", 3)
		graph.set_data(live_x, live_rate, live_reach)

func _sample_swim() -> void:
	if not live_snapshot.has("bank_distance_mm"):
		return
	var t: float = session_s
	if not swim_x.is_empty() and t - swim_x[swim_x.size() - 1] < 2.0:
		return
	swim_x.append(t)
	swim_bank.append(live_snapshot.bank_distance_mm / 10.0)
	swim_speed.append(live_snapshot.rolling_speed_mm_s)
	if swim_x.size() > 5400: # three hours
		swim_x = swim_x.slice(1)
		swim_bank = swim_bank.slice(1)
		swim_speed = swim_speed.slice(1)

# The graph docks along the bottom, full width; the sidebar floats above it.
func _place_bank_graph() -> void:
	super._place_bank_graph()
	if graph == null:
		return
	var margin := sidebar.offset_left
	var h: float = graph.wanted_height()
	graph.anchor_left = 0.0
	graph.anchor_right = 1.0
	graph.anchor_top = 1.0
	graph.anchor_bottom = 1.0
	graph.offset_left = margin
	graph.offset_right = -margin
	graph.offset_bottom = -margin
	graph.offset_top = -margin - h
	sidebar.offset_bottom = -margin - h - 8.0

# ---- Trail on the pond ------------------------------------------------------------------
func _set_trail(seconds: float) -> void:
	trail_s = seconds
	for i in TRAILS.size():
		if TRAILS[i][1] == seconds and trail_select != null:
			trail_select.select(i)
	route_view.visible = seconds > 0.0
	route_view.material_override.vertex_color_use_as_albedo = true
	route_view.material_override.albedo_color = Color.WHITE
	route_sample = NAN
	_draw_route()
	_save_settings()

# The last `trail_s` seconds of path, fading out toward its oldest end.
func _draw_route() -> void:
	if not route_view.visible or locator.last_sample == route_sample:
		return
	route_sample = locator.last_sample
	route.clear_surfaces()
	var count := locator.trail.size()
	var keep := count if is_inf(trail_s) else mini(count, int(trail_s / locator.TRAIL_STEP))
	if keep < 2:
		return
	route.surface_begin(Mesh.PRIMITIVE_LINE_STRIP)
	for k in keep:
		var point: Vector2 = locator.trail[count - keep + k]
		var age := 1.0 - float(k) / float(keep - 1) # 1 oldest, 0 newest
		var alpha := 0.85 if is_inf(trail_s) else 0.85 * (1.0 - age * age)
		route.surface_set_color(Color(1.0, 0.88, 0.59, alpha))
		route.surface_add_vertex(Vector3(point.x, route_depth, point.y) / METRES_PER_UNIT)
	route.surface_end()

# ---- Overlay hint ------------------------------------------------------------------------
func _build_overlay() -> void:
	overlay = Label.new()
	overlay.add_theme_font_size_override("font_size", 18)
	overlay.add_theme_color_override("font_color", WARM)
	overlay.add_theme_color_override("font_outline_color", Color("0d2620"))
	overlay.add_theme_constant_override("outline_size", 6)
	overlay.mouse_filter = Control.MOUSE_FILTER_IGNORE
	overlay.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	overlay.set_anchors_preset(Control.PRESET_TOP_WIDE)
	overlay.offset_top = 18
	sidebar.get_parent().add_child(overlay)

func _show_overlay_hint() -> void:
	if overlay == null or toast_s > 0.0:
		return
	overlay.text = "Click the water to drop a food pellet" if mode == Mode.FEED and pellets.is_empty() else ""
	_place_overlay()

func _toast(text: String) -> void:
	overlay.text = text
	toast_s = 2.5
	_place_overlay()

func _place_overlay() -> void:
	overlay.offset_left = _gutter()
	overlay.offset_right = 0

func _fit_camera() -> void:
	super._fit_camera()
	locator.custom_minimum_size.y = minf(locator.custom_minimum_size.y, 112.0)
	if overlay != null:
		_place_overlay()

func _toggle_controls() -> void:
	super._toggle_controls()
	if overlay != null:
		_place_overlay()

# ---- Remembered settings -------------------------------------------------------------------
func _load_settings() -> void:
	var cfg := ConfigFile.new()
	if cfg.load(SETTINGS_PATH) != OK:
		return
	mode = cfg.get_value("app", "mode", Mode.FEED)
	var t: Variant = cfg.get_value("app", "trail_s", 120.0)
	trail_s = INF if t is String else float(t)

func _save_settings() -> void:
	if feed_box == null:
		return
	var cfg := ConfigFile.new()
	cfg.set_value("app", "mode", int(mode))
	cfg.set_value("app", "trail_s", "full" if is_inf(trail_s) else trail_s)
	cfg.save(SETTINGS_PATH)

# Moves a scene node to a new parent, keeping it reachable by its %UniqueName.
func _move(node: Node, parent: Node) -> void:
	node.reparent(parent)
	node.owner = self
	node.unique_name_in_owner = true

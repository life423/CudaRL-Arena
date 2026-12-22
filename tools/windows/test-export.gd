extends SceneTree
# Run by the exported executable with --script, never shipped inside the game.
var app: Node
var variant := OS.get_environment("POND_TEST")
var out := OS.get_environment("POND_OUTPUT")
var frame := 0
var stopping := false
var started := Time.get_ticks_msec()

func _init() -> void:
	print("TEST ", variant, " data=", OS.get_user_data_dir())
	if not OS.get_user_data_dir().replace("\\", "/").begins_with(OS.get_environment("APPDATA").replace("\\", "/") + "/"):
		print("FAILED user data isolation")
		quit(2)
		return
	var scene := load("res://flexible_tail_preview.tscn") as PackedScene
	app = scene.instantiate()
	root.add_child(app)

func finish(ok: bool, message: String) -> bool:
	print("PASS " if ok else "FAILED ", variant, " ", message)
	app._stop_learner()
	quit(0 if ok else 1)
	return true

func drop(distance: float, angle: float) -> void:
	var h: Vector3 = app.live_snapshot.heading
	h.y = 0
	var at: Vector3 = app.live_snapshot.com_m + h.normalized().rotated(Vector3.UP, deg_to_rad(angle)) * distance
	at.y = 0
	app._drop_pellet(app.camera.unproject_position(at / app.METRES_PER_UNIT))

func _process(_delta: float) -> bool:
	if app == null:
		return false
	frame += 1
	if Time.get_ticks_msec() - started > 145000:
		return finish(false, "timeout")
	if frame < 15:
		return false
	if app.live_motor == null or not app.live_error.is_empty():
		return finish(false, "native " + app.live_error)
	if frame == 15:
		print("Initial policy ", app.policy_version, " previous ", app.previous_session)
		app._set_mode(app.Mode.FEED)
		if app.policy_version != 0 or FileAccess.file_exists(app.RUN_DIR + "state.bin"):
			return finish(false, "expected fresh start")
		if variant == "restore":
			if app.continue_button.disabled:
				return finish(false, "no session")
			app.continue_button.pressed.emit()
			var expected := OS.get_environment("POND_HASH")
			var restored := FileAccess.get_sha256(app.RUN_DIR + "state.bin")
			if restored != expected or app.policy_version <= 0:
				return finish(false, "restore mismatch " + restored)
			print("Restored policy ", app.policy_version, " hash ", restored)
			app.forget_dialog.confirmed.emit()
			if app.policy_version != 0 or app.continue_button.disabled:
				return finish(false, "start fresh failed")
			app.continue_button.pressed.emit()
			return finish(FileAccess.get_sha256(app.RUN_DIR + "state.bin") == expected and app.policy_version > 0, "continued after Start fresh")
		if variant == "capture":
			app.learn_toggle.button_pressed = false
			app._set_mode(app.Mode.SWIM)
		else:
			drop(.08, 0)
			if app.pellets.is_empty():
				return finish(false, "pellet drop rejected")
	if variant == "capture":
		if frame == 100:
			app._set_mode(app.Mode.FEED)
			drop(.065, 0)
			drop(.072, 55)
			drop(.092, -45)
		if frame in [90, 155, 260]:
			var path := out.path_join("shot-%d.png" % frame)
			var pond := root.get_texture().get_image().get_region(Rect2i(470, 96, 1060, 900))
			if pond.save_png(out.path_join("pond-%d.png" % frame)) != OK:
				return finish(false, "pond capture")
			if root.get_texture().get_image().save_png(path) != OK:
				return finish(false, "screenshot")
		if frame >= 265:
			return finish(true, "rendered")
	elif variant == "nocuda":
		if not app.learner_error.is_empty():
			if app.mode != app.Mode.SWIM: print("Learner warning ", app.learner_error)
			app._set_mode(app.Mode.SWIM)
			if app.session_s > 3:
				return finish(not app.learning_enabled and app.live_snapshot.time_s > 0, "Swim responsive")
		if app.session_s > 16:
			return finish(false, "missing warning")
	elif variant == "learn":
		if not app.learner_error.is_empty() and not stopping:
			return finish(false, app.learner_error)
		if app.policy_version > 0 and not stopping:
			print("Published ",app.policy_version)
			app._stop_learner()
			stopping = true
		if stopping and (app.learner_pid <= 0 or not OS.is_process_running(app.learner_pid)):
			return finish(FileAccess.file_exists(app.RUN_DIR + "state.bin"), "first session saved")
	return false

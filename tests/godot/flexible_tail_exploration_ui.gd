extends SceneTree

var checks := 0
var failures: Array[String] = []
var output := ""
var rendered := false

func verify(ok: bool, label: String) -> void:
	checks += 1
	if not ok:
		failures.append(label)
		push_error(label)

func _initialize() -> void:
	call_deferred("_run")

func _capture(name: String) -> void:
	await process_frame
	await process_frame
	if rendered:
		await RenderingServer.frame_post_draw
		verify(root.get_texture().get_image().save_png(output.path_join(name + ".png")) == OK, "screenshot")

func _run() -> void:
	for arg in OS.get_cmdline_user_args():
		if arg.begins_with("--output="):
			output = arg.trim_prefix("--output=")
	rendered = DisplayServer.get_name() != "headless" and not output.is_empty()
	var scene = load(ProjectSettings.get_setting("application/run/main_scene")).instantiate()
	root.add_child(scene)
	scene.set_process(false)
	verify(scene.playing and not scene.reviewing and scene.live_snapshot.autonomous, "auto-start live policy")
	verify(scene.play.text == "Pause", "pause is first action")
	verify(scene.get_node("%LoopReplay").button_pressed, "recorded replays loop by default")
	var start: Vector3 = scene.live_snapshot.com_m
	for i in 120:
		scene._process(0.08)
	verify(scene.live_snapshot.com_m.distance_to(start) > 0.02, "real center of mass moved")
	verify(scene.live_snapshot.fault == 0 and scene.live_snapshot.chooser_decisions > 0, "native chooser ran")
	scene.play.pressed.emit()
	var frozen: float = scene.live_snapshot.time_s
	scene._process(1.0)
	verify(not scene.playing and scene.live_snapshot.time_s == frozen, "pause freezes world")
	scene.rate.select(2)
	scene.play.pressed.emit()
	scene._process(0.08)
	verify(is_equal_approx(float(scene.live_snapshot.time_s) - frozen, 0.32), "4x runs four native ticks")
	scene.rate.select(0)
	frozen = scene.live_snapshot.time_s
	scene.get_node("%SwitchMode").pressed.emit()
	verify(scene.reviewing and scene.playing and scene.timeline.max_value == 1800.0, "latest swim opens")
	scene._process(1800.0)
	verify(scene.playing and scene.elapsed == 0.0, "long replay wraps without stopping")
	scene.get_node("%LoopReplay").button_pressed = false
	scene._process(1800.0)
	verify(not scene.playing and scene.elapsed == 1800.0, "replay can stop when looping is off")
	scene.get_node("%LoopReplay").button_pressed = false
	for i in 7:
		scene.recordings.select(i)
		scene.recordings.item_selected.emit(i)
		var length_s: float = [1800.0,1800.0,1800.0,1800.0,6.0,18.0,20.0][i]
		verify(scene.recorded.duration == length_s and scene.playing, "duration %d" % i)
		scene.timeline.value = length_s * 0.6
		verify(is_equal_approx(scene.elapsed, length_s * 0.6), "seek %d" % i)
		verify(scene.follow_center.is_finite() and scene.head.quaternion.is_normalized(), "valid pose")
		scene._process(length_s)
		verify(scene.play.text == "Replay" and not scene.playing, "end without wrap")
		scene.play.pressed.emit()
		verify(scene.playing and scene.elapsed == 0.0, "play from end")
	scene._toggle_study_routes()
	verify(scene.locator.study_routes.size() == 4, "all four study routes shown")
	for route in scene.locator.study_routes:
		verify(route.size() == 4501, "complete 30-minute route sampled at 0.4s")
	scene._toggle_study_routes()
	verify(scene.locator.study_routes.is_empty(), "study route overlay hides")
	scene.recordings.select(1)
	scene.recordings.item_selected.emit(1)
	scene._seek(742.4)
	verify(scene.locator.trail.size() <= 300 and scene.locator.trail.size() > 200, "bounded trail after seek")
	verify(scene.live_snapshot.time_s == frozen, "replay preserves live time")
	scene.get_node("%SwitchMode").pressed.emit()
	verify(scene.playing and not scene.reviewing and scene.live_snapshot.time_s == frozen, "resume same live state")
	var sizes := [Vector2i(1100,760), Vector2i(390,844), Vector2i(768,1024), Vector2i(844,390)]
	if rendered:
		for dims in sizes:
			root.size = dims
			await process_frame
			scene._fit_camera()
			scene.zoom_span = scene.close_span
			scene._zoom_by(1.0)
			await _capture("%dx%d-live" % [dims.x,dims.y])
			var viewport := Rect2(Vector2.ZERO, Vector2(root.size))
			verify(root.size == dims, "requested size")
			verify(viewport.encloses(scene.sidebar.get_global_rect()), "sidebar fits")
			for id in ["Play","PondView","ZoomIn","ZoomOut","Rate","SwitchMode","Details","HideControls"]:
				var button: Control = scene.get_node("%"+id)
				verify(button.size.y >= 44 and button.size.x >= 44, "touch target " + id)
				verify(button.get_global_rect().end.x <= scene.sidebar.get_global_rect().end.x+1, "column width " + id)
			var subject: Vector2 = scene.camera.unproject_position(scene.follow_center)
			verify(subject.x > scene.sidebar.get_global_rect().end.x and viewport.has_point(subject), "swimmer framed")
			scene.pond_view.pressed.emit()
			await _capture("%dx%d-pond" % [dims.x,dims.y])
			verify(scene.showing_pond and scene.zoom_out.disabled, "full pond")
			for i in 32:
				var point: Vector2 = scene.habitat._shore_point(TAU*i/32.0, 1.0) / scene.METRES_PER_UNIT
				var screen: Vector2 = scene.camera.unproject_position(Vector3(point.x, 0.0, point.y))
				verify(viewport.has_point(screen) and (not scene.sidebar.visible or screen.x > scene.sidebar.offset_right), "uncropped shoreline")
			if not scene.sidebar.visible:
				scene.get_node("%ShowControls").pressed.emit()
			scene.pond_view.pressed.emit()
			scene.get_node("%SwitchMode").pressed.emit()
			scene._seek(742.4)
			await _capture("%dx%d-replay" % [dims.x,dims.y])
			scene.get_node("%Details").button_pressed = true
			await process_frame
			scene.sidebar.ensure_control_visible(scene.get_node("%HideControls"))
			await _capture("%dx%d-details" % [dims.x,dims.y])
			verify(scene.sidebar.get_global_rect().encloses(scene.get_node("%HideControls").get_global_rect()), "can reach bottom")
			scene.get_node("%Details").button_pressed = false
			scene.sidebar.scroll_vertical = 0
			scene.get_node("%SwitchMode").pressed.emit()
		scene.get_node("%HideControls").pressed.emit()
		await _capture("hidden")
		verify(not scene.sidebar.visible and scene.get_node("%ShowControls").visible, "collapse sidebar")
		scene.get_node("%ShowControls").pressed.emit()
		var before: float = scene.zoom_span
		var key := InputEventKey.new()
		key.keycode = KEY_MINUS
		key.pressed = true
		Input.parse_input_event(key)
		await process_frame
		verify(scene.zoom_span > before, "keyboard zoom")
		var pinch := InputEventMagnifyGesture.new()
		pinch.position = Vector2(600,200)
		pinch.factor = 1.1
		before = scene.zoom_span
		Input.parse_input_event(pinch)
		await process_frame
		verify(is_equal_approx(scene.zoom_span, before/1.1), "pinch zoom")
		var wheel := InputEventMouseButton.new()
		wheel.position = Vector2(600,200)
		wheel.pressed = true
		wheel.button_index = MOUSE_BUTTON_WHEEL_DOWN
		before = scene.zoom_span
		Input.parse_input_event(wheel)
		await process_frame
		verify(scene.zoom_span > before, "wheel over pond")
		wheel.position = Vector2(48,160)
		before = scene.zoom_span
		Input.parse_input_event(wheel)
		await process_frame
		verify(scene.zoom_span == before, "sidebar scrolling isolated")
	scene.get_node("%Restart").pressed.emit()
	verify(scene.live_snapshot.time_s == 0.0 and scene.playing, "explicit restart only")
	var result := {"pass": failures.is_empty(), "checks": checks, "failures": failures, "rendered": rendered, "optimizer_updates": 0}
	if not output.is_empty():
		FileAccess.open(output.path_join("ui-result.json"),FileAccess.WRITE).store_string(JSON.stringify(result,"\t"))
	print(JSON.stringify(result))
	scene.queue_free()
	quit(0 if failures.is_empty() else 1)

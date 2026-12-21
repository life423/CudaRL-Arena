extends SceneTree
## Automated check of the Tadpole Pond app: starts in Feed, drops pellets ahead of
## the creature, switches to Swim and back, and saves screenshots.
##   Godot --path build/godot-pond -s res://app_check.gd
## Environment: CHECK_SECONDS (default 40), CHECK_LEARN (1 = run the GPU learner),
## CAPTURE_OUT (PNG path prefix; shots in Feed, Swim, then Feed with the Live view).
var frames := 0
var main: Node
var seconds := 40.0
var learn := false
var started_ms := 0
var shots := 0

func _init() -> void:
	var scene: PackedScene = load("res://flexible_tail_preview.tscn")
	main = scene.instantiate()
	root.add_child(main)
	seconds = float(OS.get_environment("CHECK_SECONDS")) if OS.has_environment("CHECK_SECONDS") else 40.0
	learn = OS.get_environment("CHECK_LEARN") == "1"
	started_ms = Time.get_ticks_msec()

func _drop_ahead(distance_m: float, angle_deg: float) -> void:
	var snap: Dictionary = main.live_snapshot
	var h: Vector3 = snap.heading
	h.y = 0.0
	h = h.normalized().rotated(Vector3.UP, deg_to_rad(angle_deg))
	var at: Vector3 = snap.com_m + h * distance_m
	at.y = 0.0
	var screen: Vector2 = main.camera.unproject_position(at / main.METRES_PER_UNIT)
	main._drop_pellet(screen)
	print("drop at %s -> pellets %d '%s'" % [at, main.pellets.size(), main.overlay.text])

func _shot() -> void:
	if OS.has_environment("CAPTURE_OUT"):
		var path := OS.get_environment("CAPTURE_OUT") + "-%d.png" % shots
		root.get_viewport().get_texture().get_image().save_png(path)
		print("saved ", path)
	shots += 1

func _process(_d: float) -> bool:
	frames += 1
	var t := (Time.get_ticks_msec() - started_ms) / 1000.0
	if frames == 60:
		main._set_mode(main.Mode.FEED)
		main.rate.select(1) # 2x
		if not learn:
			main.learn_toggle.button_pressed = false
		_drop_ahead(0.08, 0.0)
		_drop_ahead(0.15, 35.0)
		_drop_ahead(0.22, -50.0)
	if frames > 60 and frames % 300 == 0:
		var s: Dictionary = main.live_snapshot
		print("t %.0f s  sim %.0f s  mode %d  policy v%d  pellets %d  eaten here %d  status %s  err '%s'" % [
			t, s.get("time_s", 0.0), main.mode, main.policy_version, main.pellets.size(),
			s.get("pellets_eaten", 0), main.status, main.live_error])
	if frames == 420:
		_shot()
		main._set_mode(main.Mode.SWIM)
		print("swim: pellets %d, food box %s" % [main.pellets.size(), main.feed_box.visible])
	if frames == 720:
		_shot()
		main._set_mode(main.Mode.FEED)
		main.graph.view_changed.emit(0)
		_drop_ahead(0.10, 10.0)
	if frames == 1000:
		_shot()
	if t > seconds:
		main._stop_learner()
		quit(0)
	return false

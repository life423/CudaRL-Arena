extends SceneTree

func _initialize() -> void:
	call_deferred("_open_pond")

func _open_pond() -> void:
	if change_scene_to_file(ProjectSettings.get_setting("application/run/main_scene")) != OK:
		push_error("Could not open Tadpole Pond.")
		quit(1)
		return
	while current_scene == null:
		await process_frame
	var pond = current_scene
	if not pond.autonomous or pond.live_motor == null or pond.live_play.disabled:
		push_error("Could not start the installed autonomous swimmer.")
		return
	var start: Vector3 = pond.live_snapshot["com_m"]
	if not pond.live_playing:
		pond.live_play.pressed.emit()
	await create_timer(2.0).timeout
	var pos: Vector3 = pond.live_snapshot["com_m"]
	print("Live autonomous swimmer: displacement %.2f mm, speed %.2f mm/s, fault %d" % [
		1000.0 * pos.distance_to(start), 1000.0 * Vector3(pond.live_snapshot["com_velocity_m_s"]).length(),
		int(pond.live_snapshot["fault"])])


extends "res://flexible_tail_preview.gd"

# Render just the app's view, without entering its live session or reading settings.
func _ready() -> void:
	set_process(false)
	$HUD.hide()
	get_viewport().msaa_3d = Viewport.MSAA_4X
	_build_world()
	var pose = JSON.parse_string(FileAccess.get_file_as_string("res://pose.json"))
	var center := Vector3(0, pose[29] * 100, 0)
	camera.size = 88 * 2.24 * 0.75
	camera.position = center + Vector3(0, 1.4, 1).normalized() * camera.size * 2
	camera.look_at(center)
	await RenderingServer.frame_post_draw
	var bed := get_viewport().get_texture().get_image()
	assert(bed.save_webp("res://pond.webp", true, 0.85) == OK)
	head.position = Vector3(pose[0], pose[1], pose[2]) * 100
	head.show()
	var spine := PackedVector3Array()
	for i in range(3, 24, 3):
		spine.append(Vector3(pose[i],pose[i+1],pose[i+2]) * 100)
	head.rotation.y = -atan2(head.position.z - spine[0].z, head.position.x - spine[0].x)
	tail_view.show()
	_draw_tail(spine, head.quaternion)
	creature_marker.position = Vector3(pose[28], pose[29], pose[30]) * 100
	creature_marker.scale = Vector3.ONE * 10
	creature_marker.show()
	await RenderingServer.frame_post_draw
	var photo := get_viewport().get_texture().get_image()
	assert(photo.save_webp("res://still.webp", true, 0.85) == OK)
	habitat.hide()
	tail_view.hide()
	creature_marker.hide()
	get_viewport().transparent_bg = true
	camera.size = 24
	for i in 64:
		var part := head if i == 0 else head.duplicate()
		if i != 0:
			add_child(part)
		part.position = camera.project_position(Vector2(208 + (i % 8) * 120, 60 + floori(i / 8.0) * 120), camera.size * 2)
		part.rotation.y = -TAU * i / 64.0
	await RenderingServer.frame_post_draw
	var atlas := get_viewport().get_texture().get_image().get_region(Rect2i(148, 0, 960, 960))
	atlas.resize(768, 768, Image.INTERPOLATE_LANCZOS)
	assert(atlas.save_webp("res://heads.webp", true, 0.94) == OK)
	get_tree().quit()

extends "res://pond_app.gd"

# Only build the presentation. The browser worker owns the native swim.
var bridge

func _ready() -> void:
	set_process_unhandled_input(false)
	set_process_unhandled_key_input(false)
	$HUD.hide()
	sidebar.hide()
	get_viewport().msaa_3d = Viewport.MSAA_4X
	_build_world()
	pond_span = habitat.water_radii_m.x * 2.24 / METRES_PER_UNIT * 0.75
	zoom_span = pond_span
	route_view.material_override.vertex_color_use_as_albedo = true
	route_view.material_override.albedo_color = Color.WHITE
	bridge = JavaScriptBridge.get_interface("pondBridge")
	bridge.ready = true

func _process(_delta: float) -> void:
	if bridge == null or bridge.frame == null:
		return
	var span: float = pond_span / bridge.zoom
	if not bridge.active:
		if not is_equal_approx(zoom_span, span):
			zoom_span = span
			_place_camera()
		return
	zoom_span = span
	# Restore the real sampled route when switching from the lightweight view.
	if bridge.frames == 0:
		var history = bridge.trail
		for i in range(0, int(history.length), 3):
			locator.trail.append(Vector2(history[i], history[i + 1]))
			locator.last_sample = history[i + 2] * 0.08
	var data = bridge.frame
	var spine := PackedVector3Array()
	for i in range(3, 24, 3):
		spine.append(Vector3(data[i], data[i+1], data[i+2]))
	var pos := Vector3(data[0], data[1], data[2])
	var com := Vector3(data[28], data[29], data[30])
	var rotation := Quaternion(Vector3.UP, -atan2(pos.z - spine[0].z, pos.x - spine[0].x))
	_render_subject(pos, rotation, spine, com, bridge.tick * 0.08, 0)
	bridge.frames += 1
	bridge.points = locator.trail.size()

func _save_settings() -> void:
	pass

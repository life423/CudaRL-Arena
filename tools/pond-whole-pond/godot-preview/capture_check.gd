extends SceneTree
var frames := 0
func _init() -> void:
	var scene: PackedScene = load("res://flexible_tail_preview.tscn")
	root.add_child(scene.instantiate())
func _process(_d: float) -> bool:
	frames += 1
	if frames == 900:
		root.get_viewport().get_texture().get_image().save_png(OS.get_environment("CAPTURE_OUT"))
		print("saved")
		quit(0)
	return false

extends SceneTree
# Native parity: run the staged bridge for 30 simulated minutes and log the COM.
func _init() -> void:
	if not ClassDB.class_exists(&"FlexibleTailLive"):
		GDExtensionManager.load_extension("res://addons/flexible_tail_live/flexible_tail_live.gdextension")
	var dir := ProjectSettings.globalize_path("res://live_data/")
	var live: Object = ClassDB.instantiate(&"FlexibleTailLive")
	if not live.load_autonomous(dir + "fitted-gait.bin", dir + "preview-motor-heading-h2-128.bin", dir + "preview-chooser-crossing-cp2-3320.bin", dir + "straight-evaluation-starts.bin"):
		print("LOAD FAILED: ", live.get_error())
		quit(2)
		return
	var out := FileAccess.open(OS.get_environment("PARITY_OUT"), FileAccess.WRITE)
	out.store_line("time_s,x,y,z,cells,fault")
	for k in range(1, 15001):
		var ok: bool = live.step_control()
		if k % 10 == 0 or not ok:
			var s: Dictionary = live.snapshot()
			var c: Vector3 = s.com_m
			out.store_line("%.2f,%.7f,%.7f,%.7f,%d,%d" % [s.time_s, c.x, c.y, c.z, s.visited_cells, s.fault])
		if not ok:
			print("FAULT: ", live.get_error())
			break
	out.close()
	print("done")
	quit(0)

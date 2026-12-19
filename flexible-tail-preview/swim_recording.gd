extends RefCounted
## Interpolate recorded native poses. No commands, inference or physics here.

const SWIMS := ["godot_rest", "northeast", "west", "southwest"]
const CLIPS := ["swim", "turn", "hold"]
const STRIDE := 32 # body xyz, quaternion xyzw, seven spine points, COM xyz, speed in mm/s
const SAMPLE_COUNT := 22501
var values := PackedFloat32Array()
var interval := 0.08
var duration := 0.0
var description := ""

func load_swim(index: int) -> bool:
	if index < 0 or index >= SWIMS.size() + CLIPS.size():
		return false
	if index < SWIMS.size():
		var path := "res://recordings/%s.bin" % SWIMS[index]
		var file := FileAccess.open(path, FileAccess.READ)
		if not file or file.get_length() != SAMPLE_COUNT * STRIDE * 4:
			return false
		values = file.get_buffer(file.get_length()).to_float32_array()
		interval = 0.08
		description = "Research replay · long-memory split 2\nNot the installed live chooser\nMotor 88 · 30-minute study run"
	else:
		# Keep the original short skill recordings on the same transport.
		var clip: Dictionary = JSON.parse_string(FileAccess.get_file_as_string(
			"res://recordings/%s.json" % CLIPS[index - SWIMS.size()]))
		values.clear()
		for frame in clip.frames:
			values.append_array(PackedFloat32Array(frame.body_position_m))
			values.append_array(PackedFloat32Array(frame.body_quaternion))
			for point in frame.spine_m:
				values.append_array(PackedFloat32Array(point))
			values.append_array(PackedFloat32Array(frame.com_m))
			values.append(_point_from(frame.com_velocity_m_s).length() * 1000.0)
		interval = 0.05
		description = "Recorded skill test"
	duration = (values.size() / STRIDE - 1) * interval
	return duration > 0.0

func _point_from(v: Array) -> Vector3:
	return Vector3(v[0], v[1], v[2])

func _point(i: int) -> Vector3:
	return Vector3(values[i], values[i + 1], values[i + 2])

func _rotation(i: int) -> Quaternion:
	return Quaternion(values[i + 3], values[i + 4], values[i + 5], values[i + 6]).normalized()

func center(time: float) -> Vector3:
	return _point(roundi(clampf(time, 0.0, duration) / interval) * STRIDE + 28)

func path(step_s: float = 0.4) -> PackedVector2Array:
	var points := PackedVector2Array()
	var stride := maxi(1, roundi(step_s / interval))
	var frame_count := values.size() / STRIDE
	for sample in range(0, frame_count, stride):
		var center_m := _point(sample * STRIDE + 28)
		points.append(Vector2(center_m.x, center_m.z))
	if frame_count > 0 and (frame_count - 1) % stride != 0:
		var center_m := _point((frame_count - 1) * STRIDE + 28)
		points.append(Vector2(center_m.x, center_m.z))
	return points

func frame(time: float) -> Dictionary:
	var sample := clampf(time, 0.0, duration) / interval
	var i := mini(floori(sample), values.size() / STRIDE - 2) * STRIDE
	var weight := clampf(sample - float(i / STRIDE), 0.0, 1.0)
	var spine := PackedVector3Array()
	for p in range(i + 7, i + 28, 3):
		spine.append(_point(p).lerp(_point(p + STRIDE), weight))
	return {
		"time_s": time, "spine_m": spine,
		"body_position_m": _point(i).lerp(_point(i + STRIDE), weight),
		"body_quaternion": _rotation(i).slerp(_rotation(i + STRIDE), weight),
		"com_m": _point(i + 28).lerp(_point(i + STRIDE + 28), weight),
		"rolling_speed_mm_s": lerpf(values[i + 31], values[i + STRIDE + 31], weight)
	}

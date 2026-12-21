extends Control
## A top-down view of the actual bank and the swimmer's last hour.
const TRAIL_STEP := 0.4
const TRAIL_POINTS := 9000 # one hour
const SEEK_POINTS := 300 # a replay seek rebuilds only the last two minutes
var show_trail := true
var outline := PackedVector2Array()
var position_m := Vector2.ZERO
var trail := PackedVector2Array()
var study_routes: Array[PackedVector2Array] = []
var extent := Vector2.ONE
var last_sample := -INF
const ROUTE_COLORS := [Color("a7e6ce"), Color("ffe197"), Color("ff927e"), Color("85c8ff")]

func configure(landscape: Node3D) -> void:
	extent = landscape.water_radii_m
	for i in range(121):
		outline.append(landscape._shore_point(TAU * i / 120.0, 1.0))
	queue_redraw()

func clear_route() -> void:
	trail.clear()
	last_sample = -INF
	queue_redraw()

func show_study_routes(routes: Array[PackedVector2Array]) -> void:
	study_routes = routes.duplicate()
	queue_redraw()

func locate(center: Vector3, time: float) -> void:
	position_m = Vector2(center.x, center.z)
	if time < last_sample:
		clear_route()
	if time - last_sample >= TRAIL_STEP - 0.0001:
		trail.append(position_m)
		if trail.size() > TRAIL_POINTS:
			trail.remove_at(0)
		last_sample = time
	queue_redraw()

func _draw() -> void:
	if outline.is_empty() or extent.x <= 0.0:
		return
	var k := minf((size.x - 12) / (2.1 * extent.x), (size.y - 10) / (2.1 * extent.y))
	var projection := Transform2D(Vector2.RIGHT * k, Vector2.DOWN * k, size * 0.5)
	var rim := projection * outline
	draw_colored_polygon(rim, Color("194e49"))
	draw_polyline(rim, Color("72b4a1"), 1.4, true)
	for index in range(study_routes.size()):
		var study_route := projection * study_routes[index]
		if study_route.size() > 1:
			draw_polyline(study_route, ROUTE_COLORS[index % ROUTE_COLORS.size()], 1.8, true)
	var route := projection * trail
	var here := projection * position_m
	route.append(here)
	if show_trail and route.size() > 1:
		draw_polyline(route, Color("a7e6ce"), 1.6, true)
	draw_circle(here, 6.0, Color("0b2827"), true, -1.0, true)
	draw_circle(here, 4.0, Color("ffe197"), true, -1.0, true)

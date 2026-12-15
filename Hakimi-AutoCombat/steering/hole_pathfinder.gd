extends Reference
# Global 8-way A* pathfinder over Pasha's capsule obstacle format:
# obstacles[i] = [centre: Vector2, radius: float, half_axis: Vector2]
# Includes anti-corner-cutting diagonal checks and greedy string-pulling LOS smoothing.

const CELL_SIZE: float = 48.0
const EDGE_MARGIN: float = 36.0
const MAX_EXPANSIONS: int = 420
const MAX_QUERIES_PER_TICK: int = 4

var _cached_sig: String = ""
var _cols: int = 0
var _rows: int = 0
var _far: Vector2 = Vector2.ZERO
var _blocked: PoolByteArray = PoolByteArray()
var _cell_cost: PoolRealArray = PoolRealArray()


static func dist_to_capsule(p: Vector2, centre: Vector2, half_axis: Vector2) -> float:
	var ax_sq = half_axis.length_squared()
	if ax_sq < 0.0001:
		return p.distance_to(centre)
	var s = clamp((p - centre).dot(half_axis) / ax_sq, -1.0, 1.0)
	return p.distance_to(centre + half_axis * s)


static func is_blocked_by_obstacles(p: Vector2, obstacles: Array, pad_r: float) -> bool:
	for ob in obstacles:
		if dist_to_capsule(p, ob[0], ob[2]) < float(ob[1]) + pad_r:
			return true
	return false


static func has_clear_los(a: Vector2, b: Vector2, obstacles: Array, pad_r: float) -> bool:
	if obstacles.empty():
		return true
	var d = a.distance_to(b)
	if d < 1.0:
		return true
	var steps = int(ceil(d / 28.0))
	if steps < 1:
		steps = 1
	for i in range(steps + 1):
		var t = float(i) / float(steps)
		var pt = a.linear_interpolate(b, t)
		for ob in obstacles:
			if dist_to_capsule(pt, ob[0], ob[2]) < float(ob[1]) + pad_r:
				return false
	return true


func sync_grid(obstacles: Array, zones: Array, body_radius: float, far: Vector2) -> void:
	if obstacles.empty() or far.x < 100.0 or far.y < 100.0:
		return
	var sig = "%d:%.0f:%.0f:%.1f:" % [obstacles.size(), far.x, far.y, body_radius]
	for ob in obstacles:
		sig += "%.0f,%.0f,%.0f;" % [ob[0].x, ob[0].y, float(ob[1])]
	if sig != _cached_sig or _cols <= 0:
		_cached_sig = sig
		_far = far
		_cols = max(4, int(ceil(far.x / CELL_SIZE)))
		_rows = max(4, int(ceil(far.y / CELL_SIZE)))
		var total = _cols * _rows
		_blocked = PoolByteArray()
		_blocked.resize(total)
		_cell_cost = PoolRealArray()
		_cell_cost.resize(total)
		var pad_r = body_radius + 8.0
		for y in range(_rows):
			for x in range(_cols):
				var idx = y * _cols + x
				var c = _cell_to_world(x, y)
				var is_blk = 0
				if c.x < EDGE_MARGIN or c.x > far.x - EDGE_MARGIN or c.y < EDGE_MARGIN or c.y > far.y - EDGE_MARGIN:
					is_blk = 1
				elif is_blocked_by_obstacles(c, obstacles, pad_r):
					is_blk = 1
				_blocked[idx] = is_blk
				_cell_cost[idx] = 0.0

	# Update lightweight puddle traversal bias
	var total_cells = _cols * _rows
	if _cell_cost.size() == total_cells:
		for i in range(total_cells):
			_cell_cost[i] = 0.0
		for z in zones:
			var cost_val = float(z[2])
			if cost_val < 3.0:
				continue
			var pos: Vector2 = z[0]
			var rx = float(z[1]) + 10.0
			var ry = float(z[4]) + 10.0 if z.size() >= 5 else rx
			var min_x = clamp(int(floor((pos.x - rx) / CELL_SIZE)), 0, _cols - 1)
			var max_x = clamp(int(ceil((pos.x + rx) / CELL_SIZE)), 0, _cols - 1)
			var min_y = clamp(int(floor((pos.y - ry) / CELL_SIZE)), 0, _rows - 1)
			var max_y = clamp(int(ceil((pos.y + ry) / CELL_SIZE)), 0, _rows - 1)
			for y in range(min_y, max_y + 1):
				for x in range(min_x, max_x + 1):
					var idx = y * _cols + x
					if _blocked[idx] != 0:
						continue
					var pt = _cell_to_world(x, y)
					var dx = (pt.x - pos.x) / max(rx, 1.0)
					var dy = (pt.y - pos.y) / max(ry, 1.0)
					if dx * dx + dy * dy <= 1.0:
						_cell_cost[idx] += 4.5


func find_detour(start: Vector2, goal: Vector2, obstacles: Array, body_radius: float, far: Vector2) -> Dictionary:
	# Returns {"path": Array, "length": float}. Empty path means either clear LOS or unreachable.
	if obstacles.empty() or _cols <= 0 or _rows <= 0:
		return {"path": [], "length": start.distance_to(goal)}
	var pad_r = body_radius + 4.0
	if has_clear_los(start, goal, obstacles, pad_r):
		return {"path": [], "length": start.distance_to(goal)}

	var sc = _nearest_walkable(_world_to_cell(start), 3)
	var gc = _nearest_walkable(_world_to_cell(goal), 3)
	if sc.x < 0 or gc.x < 0:
		return {"path": [], "length": start.distance_to(goal)}

	var start_idx = int(sc.y) * _cols + int(sc.x)
	var goal_idx = int(gc.y) * _cols + int(gc.x)
	if start_idx == goal_idx:
		return {"path": [], "length": start.distance_to(goal)}

	var g_score = {}
	var came_from = {}
	var closed = {}
	g_score[start_idx] = 0.0
	var open_heap = []
	_heap_push(open_heap, [_heuristic(int(sc.x), int(sc.y), int(gc.x), int(gc.y)), start_idx])

	var best_idx = start_idx
	var best_h = 1e18
	var exp_count = 0
	var found = false
	var dirs = [
		[1, 0, 1.0], [-1, 0, 1.0], [0, 1, 1.0], [0, -1, 1.0],
		[1, 1, 1.41421], [1, -1, 1.41421], [-1, 1, 1.41421], [-1, -1, 1.41421]
	]

	while not open_heap.empty() and exp_count < MAX_EXPANSIONS:
		var top = _heap_pop(open_heap)
		var cur = int(top[1])
		if closed.has(cur):
			continue
		closed[cur] = true
		exp_count += 1
		if cur == goal_idx:
			found = true
			best_idx = cur
			break
		var cx = cur % _cols
		var cy = cur / _cols
		var ch = _heuristic(cx, cy, int(gc.x), int(gc.y))
		if ch < best_h:
			best_h = ch
			best_idx = cur
		var cg = float(g_score[cur])
		for d in dirs:
			var dx = int(d[0])
			var dy = int(d[1])
			var nx = cx + dx
			var ny = cy + dy
			if nx < 0 or nx >= _cols or ny < 0 or ny >= _rows:
				continue
			var n_idx = ny * _cols + nx
			if closed.has(n_idx) or _blocked[n_idx] != 0:
				continue
			if dx != 0 and dy != 0:
				if _blocked[cy * _cols + nx] != 0 or _blocked[ny * _cols + cx] != 0:
					continue
			var tg = cg + float(d[2]) + float(_cell_cost[n_idx])
			if tg < float(g_score.get(n_idx, 1e18)):
				came_from[n_idx] = cur
				g_score[n_idx] = tg
				_heap_push(open_heap, [tg + _heuristic(nx, ny, int(gc.x), int(gc.y)), n_idx])

	if not found and best_idx == start_idx:
		return {"path": [], "length": start.distance_to(goal) * 2.5}

	var raw = []
	var tr_idx = best_idx
	while tr_idx != start_idx:
		raw.push_back(_cell_to_world(tr_idx % _cols, tr_idx / _cols))
		if not came_from.has(tr_idx):
			break
		tr_idx = int(came_from[tr_idx])
	raw.invert()
	if found and not is_blocked_by_obstacles(goal, obstacles, pad_r):
		if raw.empty():
			raw.push_back(goal)
		else:
			raw[raw.size() - 1] = goal

	# String-pulling LOS smoothing
	var smooth = [start]
	var anchor = start
	var idx = 0
	while idx < raw.size():
		var farthest = idx
		var j = raw.size() - 1
		while j > idx:
			if has_clear_los(anchor, raw[j], obstacles, pad_r):
				farthest = j
				break
			j -= 1
		var pt = raw[farthest]
		smooth.push_back(pt)
		anchor = pt
		idx = farthest + 1

	var total_len = 0.0
	for k in range(smooth.size() - 1):
		total_len += smooth[k].distance_to(smooth[k + 1])
	return {"path": smooth, "length": total_len}


func _world_to_cell(p: Vector2) -> Vector2:
	return Vector2(
		clamp(int(floor(p.x / CELL_SIZE)), 0, _cols - 1),
		clamp(int(floor(p.y / CELL_SIZE)), 0, _rows - 1)
	)


func _cell_to_world(gx: int, gy: int) -> Vector2:
	return Vector2((float(gx) + 0.5) * CELL_SIZE, (float(gy) + 0.5) * CELL_SIZE)


func _nearest_walkable(cell: Vector2, max_r: int) -> Vector2:
	var sx = int(cell.x)
	var sy = int(cell.y)
	if sx >= 0 and sx < _cols and sy >= 0 and sy < _rows and _blocked[sy * _cols + sx] == 0:
		return cell
	var best = Vector2(-1, -1)
	var best_sq = 1e18
	for r in range(1, max_r + 1):
		for dy in range(-r, r + 1):
			for dx in range(-r, r + 1):
				if abs(dx) != r and abs(dy) != r:
					continue
				var nx = sx + dx
				var ny = sy + dy
				if nx < 0 or nx >= _cols or ny < 0 or ny >= _rows:
					continue
				if _blocked[ny * _cols + nx] == 0:
					var d_sq = float(dx * dx + dy * dy)
					if d_sq < best_sq:
						best_sq = d_sq
						best = Vector2(nx, ny)
		if best.x >= 0:
			return best
	return best


static func _heuristic(ax: int, ay: int, bx: int, by: int) -> float:
	var dx = abs(float(ax - bx))
	var dy = abs(float(ay - by))
	return (dx + dy) + (1.41421 - 2.0) * min(dx, dy)


static func _heap_push(heap: Array, item: Array) -> void:
	heap.push_back(item)
	var i = heap.size() - 1
	while i > 0:
		var p = (i - 1) / 2
		if float(heap[i][0]) < float(heap[p][0]):
			var tmp = heap[i]
			heap[i] = heap[p]
			heap[p] = tmp
			i = p
		else:
			break


static func _heap_pop(heap: Array) -> Array:
	var top = heap[0]
	var last = heap.pop_back()
	if not heap.empty():
		heap[0] = last
		var n = heap.size()
		var i = 0
		while true:
			var left = i * 2 + 1
			var right = left + 1
			var smallest = i
			if left < n and float(heap[left][0]) < float(heap[smallest][0]):
				smallest = left
			if right < n and float(heap[right][0]) < float(heap[smallest][0]):
				smallest = right
			if smallest != i:
				var tmp = heap[i]
				heap[i] = heap[smallest]
				heap[smallest] = tmp
				i = smallest
			else:
				break
	return top

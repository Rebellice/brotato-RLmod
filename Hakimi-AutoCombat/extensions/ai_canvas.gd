extends Node2D

const OnlineCompat = preload("res://mods-unpacked/Hakimi-AutoCombat/online_compat.gd")


func _process(_delta: float) -> void:
	var opts = get_node_or_null("/root/HakimiAutobattlerOptions")
	if opts != null and bool(opts.enable_ai_visuals):
		update()


func _pick_local_player(main_node):
	if main_node == null or not ("_players" in main_node) or main_node._players.empty():
		return null
	for p in main_node._players:
		if is_instance_valid(p) and OnlineCompat.owns_player(self, int(p.player_index)):
			return p
	return main_node._players[0] if is_instance_valid(main_node._players[0]) else null


func _draw_ellipse_outline(center: Vector2, rx: float, ry: float, col: Color, width: float = 2.0) -> void:
	var pts = PoolVector2Array()
	var steps = 28
	for i in range(steps + 1):
		var a = float(i) * TAU / float(steps)
		pts.append(center + Vector2(cos(a) * rx, sin(a) * ry))
	draw_polyline(pts, col, width, true)


func _draw_capsule_outline(center: Vector2, r: float, ax: Vector2, col: Color) -> void:
	if ax.length_squared() < 1.0:
		draw_arc(center, r, 0.0, TAU, 24, col, 2.5)
		return
	var u = ax.normalized()
	var n = Vector2(-u.y, u.x)
	var a = center - ax
	var b = center + ax
	draw_arc(a, r, u.angle() + PI * 0.5, u.angle() + PI * 1.5, 16, col, 2.5)
	draw_arc(b, r, u.angle() - PI * 0.5, u.angle() + PI * 0.5, 16, col, 2.5)
	draw_line(a + n * r, b + n * r, col, 2.5)
	draw_line(a - n * r, b - n * r, col, 2.5)


func _draw():
	var main = get_node_or_null("/root/Main")
	var options_node = get_node_or_null("/root/HakimiAutobattlerOptions")
	if main == null or options_node == null or not bool(options_node.enable_ai_visuals):
		return
	var wt = main._wave_timer if ("_wave_timer" in main) else null
	if wt == null or wt.time_left < 0.05:
		return

	var player = _pick_local_player(main)
	if player == null or not is_instance_valid(player) or ("dead" in player and player.dead):
		return

	var weapon_range = 1000.0
	if "current_weapons" in player:
		for weapon in player.current_weapons:
			if is_instance_valid(weapon) and weapon.current_stats != null:
				var max_r = float(weapon.current_stats.max_range)
				if max_r < weapon_range:
					weapon_range = max_r
	draw_arc(player.position, weapon_range, 0.0, TAU, 64, Color(1.0, 0.2, 0.2, 0.35), 1.5)

	var beh = null
	if ("_current_movement_behavior" in player) and is_instance_valid(player._current_movement_behavior):
		beh = player._current_movement_behavior
	elif ("_movement_behavior" in player) and is_instance_valid(player._movement_behavior):
		beh = player._movement_behavior
	if beh == null:
		return

	var world = beh._world if ("_world" in beh) else null
	var arb = beh._arbiter if ("_arbiter" in beh) else null

	# Draw hole capsules & elliptical zones from WorldView
	if world != null:
		if "obstacles" in world:
			for ob in world.obstacles:
				_draw_capsule_outline(ob[0], float(ob[1]), ob[2], Color(0.95, 0.3, 0.25, 0.85))
		if "zones" in world:
			for z in world.zones:
				var z_col = Color(0.25, 0.95, 0.35, 0.75) if float(z[2]) >= 4.0 else Color(0.85, 0.65, 0.2, 0.55)
				if z.size() >= 5:
					_draw_ellipse_outline(z[0], float(z[1]), float(z[4]), z_col, 2.0)
				else:
					draw_arc(z[0], float(z[1]), 0.0, TAU, 24, z_col, 2.0)

	# Draw Arbiter A* detour path, 2-step MPC trajectory, and chosen heading
	if arb != null:
		if ("last_astar_path" in arb) and arb.last_astar_path.size() >= 2:
			var a_pts = PoolVector2Array()
			for pt in arb.last_astar_path:
				a_pts.append(pt)
			draw_polyline(a_pts, Color(0.2, 0.9, 1.0, 0.85), 2.5, true)
			for i in range(1, arb.last_astar_path.size()):
				draw_circle(arb.last_astar_path[i], 6.0, Color(0.2, 0.9, 1.0, 0.9))

		if ("last_mpc_path" in arb) and arb.last_mpc_path.size() >= 2:
			var m_pts = PoolVector2Array()
			for pt in arb.last_mpc_path:
				m_pts.append(pt)
			draw_polyline(m_pts, Color(1.0, 0.85, 0.15, 0.9), 3.0, true)
			draw_circle(arb.last_mpc_path[1], 7.0, Color(1.0, 0.85, 0.15, 0.95))

	# Draw recent Hextech Dash vector (fades over 0.65s)
	if ("last_dash_vis_ms" in beh) and beh.last_dash_vis_ms > 0:
		var age = OS.get_ticks_msec() - int(beh.last_dash_vis_ms)
		if age >= 0 and age < 650:
			var alpha = 1.0 - float(age) / 650.0
			var d_col = Color(1.0, 0.25, 0.95, alpha)
			draw_line(beh.last_dash_from, beh.last_dash_to, d_col, 3.5)
			draw_arc(beh.last_dash_to, 26.0, 0.0, TAU, 24, d_col, 2.5)

	# Draw current chosen movement arrow
	if ("last_move_dir" in beh) and beh.last_move_dir != Vector2.ZERO:
		draw_line(player.position, player.position + beh.last_move_dir.normalized() * 80.0, Color(1.0, 1.0, 1.0, 0.95), 3.0)

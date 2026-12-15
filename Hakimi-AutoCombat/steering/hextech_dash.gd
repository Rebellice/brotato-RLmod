extends Reference
# Untargetable-Hextech active dash tactical evaluator.
# Samples 16 compass headings at exact Hextech dash_distance, hard-vetoes landing
# inside Hole capsules, evaluates post-invincibility survival at t in [0.50, 0.75, 1.00],
# and triggers player.dash() cleanly via caller's _dash_override_dir.

const HolePathfinder = preload("res://mods-unpacked/Hakimi-AutoCombat/steering/hole_pathfinder.gd")

const DASH_DIRS: int = 16
const MIN_DASH_TRAVEL: float = 95.0
const INVINCIBLE_UNTIL: float = 0.50   # 0.25s dash + 0.25s landing protection


static func can_dash(player) -> bool:
	if player == null or not is_instance_valid(player):
		return false
	if not player.has_method("dash") or not player.has_method("hextech_dash_distance_for_speed"):
		return false
	if not ("_is_dashing" in player) or not ("on_dash_cooldown" in player) or not ("_move_locked" in player):
		return false
	if player._is_dashing or player._move_locked:
		return false
	if ("dead" in player and player.dead) or ("cleaning_up" in player and player.cleaning_up):
		return false
	if ("hextech_demon_entering" in player) and player.hextech_demon_entering:
		return false
	if ("_hextech_abilities_disabled" in player) and player._hextech_abilities_disabled:
		return false
	var tree = player.get_tree()
	if tree != null and tree.root != null:
		var svc = tree.root.get_node_or_null("HextechService")
		if svc != null and svc.has_method("has_dash"):
			var pi = int(player.player_index) if ("player_index" in player) else 0
			if not bool(svc.call("has_dash", pi)):
				return false
	var cost = int(player.hextech_dash_charge_cost()) if player.has_method("hextech_dash_charge_cost") else 1
	if player.on_dash_cooldown and cost > 0:
		return false
	return true


static func dash_distance(player) -> float:
	var pi = int(player.player_index) if ("player_index" in player) else 0
	var spd_bonus = Utils.get_capped_stat(Keys.stat_speed_hash, pi)
	return float(player.hextech_dash_distance_for_speed(spd_bonus))


static func _ellipse_penetration(pt: Vector2, z: Array) -> float:
	var c: Vector2 = z[0]
	if z.size() >= 5:
		var rx = max(float(z[1]), 1.0)
		var ry = max(float(z[4]), 1.0)
		var dx = (pt.x - c.x) / rx
		var dy = (pt.y - c.y) / ry
		var en = sqrt(dx * dx + dy * dy)
		if en < 1.0:
			return (1.0 - en) * min(rx, ry)
		return 0.0
	return max(float(z[1]) - pt.distance_to(c), 0.0)


func evaluate_dash(player, p0: Vector2, body_radius: float, far: Vector2, world, arbiter, best_walk_threat_cost: float, current_hp: float) -> Dictionary:
	var hp_frac = clamp(current_hp / max(float(world.max_hp) if ("max_hp" in world) else 20.0, 1.0), 0.0, 1.0)
	var charge_cost = int(player.hextech_dash_charge_cost()) if player.has_method("hextech_dash_charge_cost") else 1

	var trigger_thresh = 5.0 if charge_cost > 0 else 2.0
	if hp_frac <= 0.50:
		trigger_thresh = 2.8 if charge_cost > 0 else 1.4
	if best_walk_threat_cost < trigger_thresh:
		return {"trigger": false}

	var dist = dash_distance(player)
	if dist < MIN_DASH_TRAVEL:
		return {"trigger": false}

	var min_x = body_radius + 16.0
	var min_y = body_radius + 16.0
	var max_x = far.x - body_radius - 16.0
	var max_y = far.y - body_radius - 16.0
	if ("_min_pos" in player) and ("_max_pos" in player) and player._max_pos.x > player._min_pos.x and player._max_pos.y > player._min_pos.y:
		min_x = player._min_pos.x
		min_y = player._min_pos.y
		max_x = player._max_pos.x
		max_y = player._max_pos.y

	var best_dir = Vector2.ZERO
	var best_land = p0
	var best_score = 1e18

	var obstacles = world.obstacles if ("obstacles" in world) else []
	var zones = world.zones if ("zones" in world) else []
	var threats = world.threats if ("threats" in world) else []
	var chargers = world.chargers if ("chargers" in world) else []
	var targets = world.targets if ("targets" in world) else []
	var rewards = world.rewards if ("rewards" in world) else []
	var pref_r = float(world.weapon_range) if ("weapon_range" in world) else 350.0
	var lethality = float(arbiter.lethality) if ("lethality" in arbiter) else 4.0
	var mitigation = float(world.mitigation) if ("mitigation" in world) else 1.0

	for k in range(DASH_DIRS):
		var a = float(k) * TAU / float(DASH_DIRS)
		var dir = Vector2(cos(a), sin(a))
		var land = Vector2(
			clamp(p0.x + dir.x * dist, min_x, max_x),
			clamp(p0.y + dir.y * dist, min_y, max_y)
		)
		if p0.distance_to(land) < MIN_DASH_TRAVEL:
			continue

		# HARD VETO: Never dash-land inside a Hole capsule!
		if HolePathfinder.is_blocked_by_obstacles(land, obstacles, body_radius + 10.0):
			continue

		var score = 0.0

		# Keep a safe buffer from hole rims on landing
		for ob in obstacles:
			var gap = HolePathfinder.dist_to_capsule(land, ob[0], ob[2]) - (float(ob[1]) + body_radius)
			if gap < 55.0:
				score += (55.0 - gap) * 0.14

		# Penalize corner trapping on landing
		var wx = min(land.x - min_x, max_x - land.x)
		var wy = min(land.y - min_y, max_y - land.y)
		if wx < 120.0:
			score += pow(1.0 - max(wx, 0.0) / 120.0, 2.0) * 8.0
		if wy < 120.0:
			score += pow(1.0 - max(wy, 0.0) / 120.0, 2.0) * 8.0

		# Elliptical acid/petrol zones at landing spot
		for z in zones:
			var pen = _ellipse_penetration(land, z)
			if pen > 0.0:
				var ramp = float(z[3]) if z.size() >= 4 else 30.0
				score += float(z[2]) * clamp(pen / max(ramp, 1.0), 0.2, 1.0) * 1.4

		# Post-invincibility threat simulation at t = 0.50s, 0.75s, 1.00s
		var near_count = 0
		for t in threats:
			var arm = float(t[5])
			var life = float(t[7])
			if life < INVINCIBLE_UNTIL:
				continue
			var dmg = float(t[3]) * mitigation
			var kind = int(t[4])
			if kind == 4: # KIND_MARK
				if land.distance_to(t[0]) < float(t[2]) + body_radius:
					score += dmg * 0.5
				continue
			var tr = float(t[2]) + body_radius + 18.0
			var tv: Vector2 = t[1]
			var min_t_dist = 1e18
			for sample_t in [0.50, 0.75, 1.00]:
				if sample_t < arm or sample_t > life:
					continue
				var t_pos = t[0] + tv * sample_t
				var d = land.distance_to(t_pos)
				if d < min_t_dist:
					min_t_dist = d
			if min_t_dist < tr:
				var pen_frac = clamp(1.0 - min_t_dist / max(tr, 1.0), 0.1, 1.0)
				var lethal = 1.0 + lethality * min(dmg / max(current_hp, 1.0), 1.0)
				score += dmg * lethal * pen_frac * 2.4
			elif min_t_dist < tr + 75.0:
				near_count += 1
				score += (1.0 - (min_t_dist - tr) / 75.0) * dmg * 0.35
		score += min(float(near_count), 5.0) * 0.8

		# Charger dash corridors at landing spot
		for ch in chargers:
			var cpos: Vector2 = ch[0]
			var rng = float(ch[1])
			var ready = float(ch[2])
			var cdmg = float(ch[3]) * mitigation
			if ready < 1.1 and land.distance_squared_to(cpos) < rng * rng:
				score += cdmg * 0.35

		# Gentle reward pull & weapon range preference
		for r in rewards:
			var rd = land.distance_to(r[0])
			if rd < 140.0 and float(r[1]) > 0.0:
				score -= float(r[1]) * 0.12 * (1.0 - rd / 140.0)

		if not targets.empty():
			var nearest_tg = 1e18
			for tg in targets:
				var d_tg = land.distance_to(tg[0])
				if d_tg < nearest_tg:
					nearest_tg = d_tg
			if nearest_tg > pref_r * 1.3:
				score += 0.6

		if score < best_score:
			best_score = score
			best_dir = dir
			best_land = land

	if best_dir == Vector2.ZERO:
		return {"trigger": false}

	var req_margin = 3.2 if charge_cost > 0 else 1.4
	if best_walk_threat_cost >= current_hp * 0.55:
		req_margin = 1.5
	if best_score + req_margin >= best_walk_threat_cost:
		return {"trigger": false}

	return {
		"trigger": true,
		"dir": best_dir,
		"land": best_land,
		"score": best_score,
	}

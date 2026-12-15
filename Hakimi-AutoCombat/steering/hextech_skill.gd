extends Reference
# Untargetable-Hextech active [R] skill tactical evaluator.
# Checks HextechService.get_player_instances(pi) for ready skills (can_trigger()),
# evaluates defensive / burst / cycle trigger conditions, and dispatches via
# HextechService._on_skill_pressed(player, pi).

const DEFENSIVE_IDS = {
	"gold_upgrade_zhonyas": true,
	"gold_vitality_surge": true,
	"prismatic_plane_shift": true,
	"prismatic_oathsworn": true,
	"prismatic_timewinder": true,
	"prismatic_polarity_reversal": true,
	"prismatic_haymaker": true,
}

const BURST_IDS = {
	"prismatic_blade_waltz": true,
	"prismatic_alpha_strike": true,
	"prismatic_infernal_trigger": true,
	"prismatic_stellar_convergence": true,
	"prismatic_arcane_storm": true,
	"prismatic_falling_star": true,
	"prismatic_facebreaker": true,
	"prismatic_biggest_snowball": true,
	"gold_clown_college": true,
	"gold_porcupine": true,
	"gold_counter_storm": true,
}

const CYCLE_IDS = {
	"prismatic_overdrive": true,
	"prismatic_bladecaller": true,
}

const SKIP_IDS = {
	"prismatic_skilled_sniper": true,
	"prismatic_oathsworn": true,
}


static func _inst_id(inst) -> String:
	if inst == null:
		return ""
	if "augment" in inst and inst.augment != null and ("id" in inst.augment):
		return str(inst.augment.id)
	if "definition" in inst and inst.definition != null and ("id" in inst.definition):
		return str(inst.definition.id)
	if "augment_id" in inst:
		return str(inst.augment_id)
	if "id" in inst:
		return str(inst.id)
	return ""


static func _is_skill_ready(inst) -> bool:
	if inst == null or not is_instance_valid(inst):
		return false
	if inst.has_method("can_trigger"):
		return bool(inst.call("can_trigger"))
	if inst.has_method("can_recall"):
		return bool(inst.call("can_recall"))
	if inst.has_method("can_throw"):
		return bool(inst.call("can_throw"))
	if inst.has_method("can_trigger_burst"):
		return bool(inst.call("can_trigger_burst"))
	if inst.has_method("hud_state"):
		var st = inst.call("hud_state")
		if st is Dictionary and st.has("prompt"):
			return bool(st["prompt"])
	return false


static func _landed_feathers(inst) -> int:
	if inst == null or not is_instance_valid(inst):
		return 0
	if inst.has_method("landed"):
		var arr = inst.call("landed")
		if arr is Array:
			return arr.size()
	if inst.has_method("hud_state"):
		var st = inst.call("hud_state")
		if st is Dictionary and st.has("count"):
			return int(st["count"])
	return 0


static func _nearest_boss_dist(player) -> float:
	if player == null or not is_instance_valid(player) or not player.is_inside_tree():
		return 1e18
	var tree = player.get_tree()
	if tree == null or tree.root == null:
		return 1e18
	var main = tree.root.get_node_or_null("Main")
	if main == null or not ("_entity_spawner" in main) or main._entity_spawner == null:
		return 1e18
	var spawner = main._entity_spawner
	if not ("bosses" in spawner) or spawner.bosses == null:
		return 1e18
	var p0 = player.global_position
	var best = 1e18
	for b in spawner.bosses:
		if not is_instance_valid(b):
			continue
		if ("dead" in b and bool(b.dead)) or ("_pending_die" in b and bool(b._pending_die)):
			continue
		var d = p0.distance_to(b.global_position)
		if d < best:
			best = d
	return best


static func try_activate(player, world, best_walk_threat_cost: float) -> bool:
	if player == null or not is_instance_valid(player) or not player.is_inside_tree():
		return false
	if ("dead" in player and bool(player.dead)) or ("cleaning_up" in player and bool(player.cleaning_up)):
		return false
	if ("_is_dashing" in player) and bool(player._is_dashing):
		return false
	if ("_hextech_abilities_disabled" in player) and bool(player._hextech_abilities_disabled):
		return false
	if ("hextech_demon_entering" in player) and bool(player.hextech_demon_entering):
		return false

	var tree = player.get_tree()
	if tree == null or tree.root == null:
		return false
	var svc = tree.root.get_node_or_null("HextechService")
	if svc == null or not svc.has_method("get_player_instances") or not svc.has_method("_on_skill_pressed"):
		return false

	var pi = int(player.player_index) if ("player_index" in player) else 0
	var instances = svc.call("get_player_instances", pi)
	if not (instances is Array) or instances.empty():
		return false

	var ready_entries: Array = []
	for inst in instances:
		if inst == null or not is_instance_valid(inst):
			continue
		if _is_skill_ready(inst):
			var aid = _inst_id(inst)
			if aid != "" and not SKIP_IDS.has(aid):
				ready_entries.push_back([aid, inst])
	if ready_entries.empty():
		return false

	var cur_hp = float(world.current_hp) if (world != null and "current_hp" in world) else 20.0
	var max_hp = float(world.max_hp) if (world != null and "max_hp" in world) else 20.0
	var hp_frac = clamp(cur_hp / max(max_hp, 1.0), 0.0, 1.0)
	var wave_left = float(world.wave_time_left) if (world != null and "wave_time_left" in world) else 1e9

	var p0 = player.global_position
	var near_420 = 0
	var near_550 = 0
	var near_600 = 0
	if world != null and ("targets" in world) and (world.targets is Array):
		for t in world.targets:
			if not (t is Array) or t.empty():
				continue
			var dist = p0.distance_to(t[0])
			if dist <= 600.0:
				near_600 += 1
				if dist <= 550.0:
					near_550 += 1
					if dist <= 420.0:
						near_420 += 1

	var boss_dist = _nearest_boss_dist(player)
	var boss_alive = boss_dist < 1e12

	var fire_id = ""
	for entry in ready_entries:
		var aid = str(entry[0])
		var inst = entry[1]
		if aid == "prismatic_bladecaller":
			var landed_n = _landed_feathers(inst)
			if landed_n >= 4 or (landed_n >= 2 and (boss_alive or near_600 >= 4 or wave_left <= 4.0)) or (landed_n >= 1 and wave_left <= 2.0):
				fire_id = aid
				break
		elif DEFENSIVE_IDS.has(aid):
			if hp_frac <= 0.55 or best_walk_threat_cost >= 7.5 or (boss_dist <= 240.0 and hp_frac <= 0.75):
				fire_id = aid
				break
		elif CYCLE_IDS.has(aid):
			if near_600 >= 3 or boss_alive:
				fire_id = aid
				break
		else:
			# BURST_IDS and fallback for any newly added active [R] augment
			if (boss_alive and boss_dist <= 550.0) or near_420 >= 6 or (wave_left <= 7.0 and near_550 >= 2) or (hp_frac <= 0.45 and near_420 >= 3):
				fire_id = aid
				break

	if fire_id == "":
		return false

	svc.call("_on_skill_pressed", player, pi)
	print("BOTLOG HEXTECH_SKILL player=%d wave=%d id=%s hp=%.2f near=%d" % [
		pi, RunData.current_wave, fire_id, hp_frac, near_420])
	return true

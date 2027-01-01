extends Reference
# Canonical BuildState serializer for Hakimi-ML (PROTOCOL.md v1).
# Pure static helpers over RunData / HextechService; no UI, no side effects.

const STAT_KEYS = [
	"stat_max_hp",
	"stat_hp_regen",
	"stat_lifesteal",
	"stat_damage",
	"stat_melee_damage",
	"stat_ranged_damage",
	"stat_elemental_damage",
	"stat_attack_speed",
	"stat_crit_chance",
	"stat_engineering",
	"stat_range",
	"stat_armor",
	"stat_dodge",
	"stat_speed",
	"stat_luck",
	"stat_harvesting",
	"stat_xp_gain",
	"stat_pickup_range",
	"stat_items_price",
	"stat_curse"
]


static func _root_node():
	var ml = Engine.get_main_loop()
	if ml is SceneTree:
		return ml.root
	if ml != null and ml.has_method("get_root"):
		return ml.get_root()
	return null


static func _tier_to_name(tier_value) -> String:
	if typeof(tier_value) == TYPE_INT or typeof(tier_value) == TYPE_REAL:
		var tv = int(tier_value)
		if tv == 1:
			return "silver"
		if tv == 2:
			return "gold"
		if tv == 3:
			return "prismatic"
		return "silver"
	var s = str(tier_value).strip_edges().to_lower()
	if s == "silver" or s == "gold" or s == "prismatic":
		return s
	return ""


static func _tier_from_id(augment_id: String) -> String:
	var lower = augment_id.to_lower()
	if lower.begins_with("silver_"):
		return "silver"
	if lower.begins_with("gold_"):
		return "gold"
	if lower.begins_with("prismatic_"):
		return "prismatic"
	return ""


static func _stat_hash_map() -> Dictionary:
	var m = {}
	for k in STAT_KEYS:
		m[Keys.generate_hash(k)] = k
	# Engine / older naming aliases that may appear in WeaponStats.scaling_stats.
	m[Keys.generate_hash("stat_hp_regeneration")] = "stat_hp_regen"
	m[Keys.generate_hash("stat_percent_damage")] = "stat_damage"
	m[Keys.generate_hash("stat_levels")] = "stat_levels"
	return m


static func stat_key_name(key) -> String:
	if typeof(key) == TYPE_STRING:
		var s = str(key)
		if s == "stat_hp_regeneration":
			return "stat_hp_regen"
		if s == "stat_percent_damage":
			return "stat_damage"
		if s == "stat_levels":
			return "stat_levels"
		return s
	var h = int(key)
	var map = _stat_hash_map()
	if map.has(h):
		return str(map[h])
	return str(h)


static func _serialize_hextech_instance(inst) -> Dictionary:
	if inst == null:
		return {}
	var aug = null
	if "augment" in inst:
		aug = inst.augment
	elif "definition" in inst:
		aug = inst.definition
	var aug_id = ""
	var tier_name = ""
	if aug != null:
		if "id" in aug:
			aug_id = str(aug.id)
		if "tier" in aug:
			tier_name = _tier_to_name(aug.tier)
	if aug_id == "" and "augment_id" in inst:
		aug_id = str(inst.augment_id)
	if aug_id == "" and "id" in inst:
		aug_id = str(inst.id)
	if tier_name == "" and "tier" in inst:
		tier_name = _tier_to_name(inst.tier)
	if tier_name == "":
		tier_name = _tier_from_id(aug_id)
	var stacks = 1
	if "stacks" in inst:
		stacks = int(inst.stacks)
	elif "stack_count" in inst:
		stacks = int(inst.stack_count)
	elif "count" in inst:
		stacks = int(inst.count)
	if aug_id == "":
		return {}
	return {"id": aug_id, "tier": tier_name, "stacks": int(max(1, stacks))}


static func serialize_effects(effects) -> Array:
	var out: Array = []
	if effects == null:
		return out
	if not (effects is Array):
		return out
	for e in effects:
		if e == null:
			continue
		if typeof(e) == TYPE_DICTIONARY:
			if not e.has("key") or not e.has("value"):
				continue
			if int(e.get("storage_method", 0)) != 0:
				continue
			if str(e.get("stat_scaled", "")) != "":
				continue
			out.push_back([str(e["key"]), float(e["value"])])
		else:
			if not ("key" in e) or not ("value" in e):
				continue
			if ("storage_method" in e) and int(e.storage_method) != 0:
				continue
			if ("stat_scaled" in e) and str(e.stat_scaled) != "":
				continue
			out.push_back([str(e.key), float(e.value)])
	return out


static func serialize_build_state(pi: int = 0, last_wave_info: Dictionary = {}) -> Dictionary:
	var character = RunData.get_player_character(pi)
	var char_id = ""
	if character != null and ("my_id" in character):
		char_id = str(character.my_id)

	var stats: Dictionary = {}
	var engine_key_map = {
		"stat_damage": "stat_percent_damage",
		"stat_hp_regen": "stat_hp_regeneration",
		"stat_items_price": "items_price",
		"stat_pickup_range": "pickup_range",
		"stat_xp_gain": "xp_gain",
	}
	for stat_key in STAT_KEYS:
		var engine_key = str(engine_key_map.get(stat_key, stat_key))
		var stat_hash = Keys.generate_hash(engine_key)
		var stat_val = RunData.get_stat(stat_hash, pi)
		if stat_val == null:
			stat_val = RunData.get_player_effect(stat_hash, pi)
		if stat_val == null:
			stat_val = 0.0
		stats[stat_key] = float(stat_val)
	stats["stat_levels"] = float(RunData.get_player_level(pi))

	var weapons: Array = []
	var held_weapons = RunData.get_player_weapons(pi)
	if held_weapons != null:
		for w in held_weapons:
			if w == null:
				continue
			var entry: Dictionary = {}
			var my_id = ""
			if "my_id" in w:
				my_id = str(w.my_id)
			var weapon_id = ""
			if "weapon_id" in w:
				weapon_id = str(w.weapon_id)
			if weapon_id == "" and my_id != "":
				var parts = my_id.split("_", true)
				if parts.size() > 1 and str(parts[parts.size() - 1]).is_valid_integer():
					var base = ""
					for pi_part in range(parts.size() - 1):
						if pi_part > 0:
							base += "_"
						base += str(parts[pi_part])
					weapon_id = base
				else:
					weapon_id = my_id
			var tier = 0
			if "tier" in w:
				tier = int(w.tier)
			var wtype = "melee"
			if "type" in w:
				if int(w.type) == int(WeaponData.Type.RANGED):
					wtype = "ranged"
			var sets: Array = []
			if ("sets" in w) and w.sets != null:
				for s in w.sets:
					if s == null:
						continue
					if "my_id" in s:
						sets.push_back(str(s.my_id))
					else:
						sets.push_back(str(s))
			var base_damage = 0.0
			var cooldown = 0.0
			var wrange = 0.0
			var scaling: Array = []
			var ws = null
			if "stats" in w:
				ws = w.stats
			if ws != null:
				if "damage" in ws:
					base_damage = float(ws.damage)
				if "cooldown" in ws:
					cooldown = float(ws.cooldown) / 60.0
				if "max_range" in ws:
					wrange = float(ws.max_range)
				elif "range" in ws:
					wrange = float(ws.range)
				if ("scaling_stats" in ws) and ws.scaling_stats != null:
					for pair in ws.scaling_stats:
						if pair == null or not (pair is Array) or pair.size() < 2:
							continue
						scaling.push_back([stat_key_name(pair[0]), float(pair[1])])
			entry["my_id"] = my_id
			entry["weapon_id"] = weapon_id
			entry["tier"] = tier
			entry["type"] = wtype
			entry["sets"] = sets
			entry["base_damage"] = base_damage
			entry["cooldown"] = cooldown
			entry["range"] = wrange
			entry["scaling"] = scaling
			weapons.push_back(entry)

	var weapon_slots = 6
	if RunData.has_method("get_max_weapons"):
		weapon_slots = int(RunData.get_max_weapons(pi))

	var items: Dictionary = {}
	var held_items = RunData.get_player_items(pi)
	if held_items != null:
		for it in held_items:
			if it == null:
				continue
			var iid = ""
			if "my_id" in it:
				iid = str(it.my_id)
			elif "id" in it:
				iid = str(it.id)
			if iid == "":
				continue
			items[iid] = int(items.get(iid, 0)) + 1

	var hextech: Array = []
	var root = _root_node()
	var svc = null
	if root != null:
		svc = root.get_node_or_null("HextechService")
	if svc != null and svc.has_method("get_player_instances"):
		var insts = svc.get_player_instances(pi)
		if insts is Array:
			for inst in insts:
				if inst == null:
					continue
				var h = _serialize_hextech_instance(inst)
				if not h.empty():
					hextech.push_back(h)

	var wave = int(RunData.current_wave)
	var next_wave_num = wave + 1
	var is_elite = false
	var is_horde = false
	var is_boss = false
	var elites_spawn = RunData.get("elites_spawn")
	if elites_spawn is Array:
		for es in elites_spawn:
			if es is Array and es.size() >= 2 and int(es[0]) == next_wave_num:
				if int(es[1]) == 0:
					is_elite = true
				elif int(es[1]) == 1:
					is_horde = true
	elif RunData.has_method("is_elite_wave"):
		is_elite = bool(RunData.is_elite_wave(0))
		is_horde = bool(RunData.is_elite_wave(1))
	if next_wave_num > 0 and next_wave_num % 20 == 0:
		is_boss = true

	var last_dmg = 0.0
	var last_hits = 0
	var last_gold = 0
	if typeof(last_wave_info) == TYPE_DICTIONARY:
		last_dmg = float(last_wave_info.get("damage_taken", 0.0))
		last_hits = int(last_wave_info.get("hits_taken", 0))
		last_gold = int(last_wave_info.get("gold_earned", 0))

	return {
		"character_id": char_id,
		"wave": wave,
		"danger": int(RunData.current_difficulty),
		"gold": int(RunData.get_player_currency(pi)),
		"hp_cur": int(RunData.get_player_current_health(pi)),
		"hp_max": int(RunData.get_player_max_health(pi)),
		"stats": stats,
		"weapons": weapons,
		"weapon_slots": weapon_slots,
		"items": items,
		"hextech": hextech,
		"next_wave": {
			"wave": next_wave_num,
			"is_elite": is_elite,
			"is_boss": is_boss,
			"is_horde": is_horde
		},
		"last_wave": {
			"damage_taken": last_dmg,
			"hits_taken": last_hits,
			"gold_earned": last_gold
		}
	}

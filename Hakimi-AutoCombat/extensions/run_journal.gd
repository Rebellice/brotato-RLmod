extends Node

# Run journal: one JSON line per finished wave, appended to user://botato_runs.jsonl
# (%APPDATA%\Brotato\botato_runs.jsonl on Steam). Unlike godot.log the file is never
# overwritten, so it builds up across sessions and can be read back to tune the bot:
# which characters and plans die where, to what, with which build.
# Added as a child of main by extensions/main.gd; main.clean_up_room() calls record_wave().

const JOURNAL_PATH = "user://botato_runs.jsonl"
const MANIFEST_PATH = "res://mods-unpacked/Hakimi-AutoCombat/manifest.json"
const BuildPlans = preload("res://mods-unpacked/Hakimi-AutoCombat/shopping/build_plans.gd")

var _wave_start_ms = 0
var _damage = []          # per player: damage taken this wave
var _hits = []            # per player: hits taken this wave
var _sources = []         # per player: {source name: damage}
var _last_source = []     # per player: source of the last hit
var _death_time = []      # per player: wave seconds at death, -1 alive
var _hooked = []
var _recorded = false


func _ready():
	_wave_start_ms = OS.get_ticks_msec()
	# A run id that lives as long as the run: set on wave 1, kept on RunData across the
	# per-wave main scene reloads. A run continued from a save gets a new id, marked resumed.
	if RunData.current_wave <= 1 or not RunData.has_meta("botato_run_id"):
		RunData.set_meta("botato_run_id", "%d-%d-%d" % [OS.get_unix_time(), OS.get_process_id(), randi() % 10000])
		RunData.set_meta("botato_run_resumed", RunData.current_wave > 1)
	for i in 4:
		_damage.append(0.0)
		_hits.append(0)
		_sources.append({})
		_last_source.append("")
		_death_time.append(-1.0)


func _process(_delta):
	var main = get_parent()
	if main == null or not "_players" in main:
		return
	if _hooked.size() == main._players.size():
		return
	for i in main._players.size():
		var player = main._players[i]
		if i < _hooked.size() or not is_instance_valid(player):
			continue
		var _e1 = player.connect("took_damage", self, "_on_took_damage", [i])
		var _e2 = player.connect("died", self, "_on_died", [i])
		_hooked.append(player)


func _on_took_damage(_unit, value, _kb, _is_crit, is_dodge, is_protected, _armor, args, _hit_type, _one_shot, i):
	if is_dodge or is_protected or i >= 4:
		return
	var src = _source_name(args)
	_damage[i] += value
	_hits[i] += 1
	_sources[i][src] = _sources[i].get(src, 0.0) + value
	_last_source[i] = src


func _on_died(_entity, _args, i):
	if i < 4 and _death_time[i] < 0:
		_death_time[i] = _wave_seconds()


# The hitbox owner, named by its scene file: an enemy ("bruiser") or a projectile
# ("proj:<scene>"). Falls back to the node name for nodes built in code.
func _source_name(args) -> String:
	if args == null or not "hitbox" in args or args.hitbox == null:
		return "?"
	var owner = args.hitbox.get_parent()
	if owner == null:
		return "?"
	var n = owner.filename.get_file().get_basename() if owner.filename != "" else _clean_name(owner.name)
	return "proj:" + n if owner is Projectile else n


func _clean_name(n) -> String:
	var s = str(n).replace("@", "")
	while s.length() > 0 and s[s.length() - 1] in "0123456789":
		s = s.substr(0, s.length() - 1)
	return s


func _wave_seconds() -> float:
	var main = get_parent()
	if main != null and "_wave_timer" in main and main._wave_timer != null:
		return stepify(main._wave_timer.wait_time - main._wave_timer.time_left, 0.1)
	return stepify((OS.get_ticks_msec() - _wave_start_ms) / 1000.0, 0.1)


func record_wave(main) -> void:
	if _recorded:
		return
	_recorded = true
	# A killing hit ends the wave from inside player.take_damage, before that call
	# emits took_damage: write once the stack has unwound, so the hit is counted.
	call_deferred("_write_wave", main)


func _write_wave(main) -> void:
	if not is_instance_valid(main):
		return
	var result = "ok"
	if main._is_run_won:
		result = "won"
	elif main._is_run_lost:
		result = "lost"
	elif main._is_wave_failed:
		result = "wave_failed"

	var options = get_node_or_null("/root/HakimiAutobattlerOptions")
	var players = []
	for i in RunData.get_player_count():
		var player = main._players[i] if i < main._players.size() else null
		# main runs clean_up_room from its own died handler, before this node hears the
		# signal, so the last player down is only marked dead here
		if is_instance_valid(player) and player.dead and _death_time[i] < 0:
			_death_time[i] = _wave_seconds()
		var character = RunData.get_player_character(i)
		var char_id = character.my_id if character != null else ""
		var weapons = []
		for w in RunData.get_player_weapons(i):
			weapons.append(w.my_id)
		var items = []
		for it in RunData.get_player_items(i):
			items.append(it.my_id)
		# the same test player_movement_behavior uses: the global toggle or this slot's bot flag
		var bot = (options != null and options.enable_autobattler) or CoopService.is_bot_by_index[i]
		var autoshop = options != null and options.enable_autoshop and CoopService.autoshop_by_index[i]
		var top = []
		for src in _sources[i].keys():
			top.append([src, int(_sources[i][src])])
		top.sort_custom(self, "_by_damage")
		players.append({
			"i": i,
			"char": char_id,
			"plan": BuildPlans.PLANS.has(char_id),
			"bot": bot,
			"autoshop": autoshop,
			"alive": is_instance_valid(player) and not player.dead,
			"died_at": _death_time[i],
			"killer": _last_source[i] if _death_time[i] >= 0 else "",
			"hp": RunData.get_player_current_health(i),
			"max_hp": RunData.get_player_max_health(i),
			"level": RunData.get_player_level(i),
			"gold": RunData.get_player_gold(i),
			"dmg_taken": int(_damage[i]),
			"hits": _hits[i],
			"dmg_sources": top.slice(0, min(3, top.size() - 1)) if top.size() > 0 else [],
			"weapons": weapons,
			"items": items,
		})

	var line = {
		"t": _timestamp(),
		"run": RunData.get_meta("botato_run_id") if RunData.has_meta("botato_run_id") else "",
		"resumed": RunData.get_meta("botato_run_resumed") if RunData.has_meta("botato_run_resumed") else false,
		"botato": _botato_version(),
		"game": ProgressData.VERSION,
		"wave": RunData.current_wave,
		"of": RunData.nb_of_waves,
		"danger": RunData.current_difficulty,
		"zone": RunData.current_zone,
		"endless": RunData.is_endless_run,
		"secs": _wave_seconds(),
		"result": result,
		"players": players,
	}
	var ml_bridge = get_node_or_null("/root/HakimiMLBridge")
	if ml_bridge != null and ml_bridge.has_method("on_wave_end"):
		var p0_dmg = float(_damage[0]) if _damage.size() > 0 else 0.0
		var p0_hits = int(_hits[0]) if _hits.size() > 0 else 0
		var p0_death = float(_death_time[0]) if _death_time.size() > 0 else -1.0
		var p0_gold = int(RunData.get_player_currency(0)) if RunData.get_player_count() > 0 else 0
		ml_bridge.on_wave_end(main, {
			"wave": RunData.current_wave,
			"result": result,
			"damage_taken": p0_dmg,
			"hits_taken": p0_hits,
			"gold": p0_gold,
			"gold_after": p0_gold,
			"death_time": p0_death,
		})
	if ml_bridge != null and ml_bridge.has_method("is_headless_render") and bool(ml_bridge.is_headless_render()):
		return
	_append(to_json(line))


func _timestamp() -> String:
	var d = OS.get_datetime()
	return "%04d-%02d-%02d %02d:%02d:%02d" % [d.year, d.month, d.day, d.hour, d.minute, d.second]


func _by_damage(a, b) -> bool:
	return a[1] > b[1]


func _botato_version() -> String:
	var f = File.new()
	if f.open(MANIFEST_PATH, File.READ) != OK:
		return "?"
	var parsed = parse_json(f.get_as_text())
	f.close()
	if typeof(parsed) == TYPE_DICTIONARY and parsed.has("version_number"):
		return str(parsed["version_number"])
	return "?"


func _append(text: String) -> void:
	var f = File.new()
	var err = f.open(JOURNAL_PATH, File.READ_WRITE) if f.file_exists(JOURNAL_PATH) else f.open(JOURNAL_PATH, File.WRITE)
	if err != OK:
		print("BOTLOG JOURNAL write failed err=%d" % err)
		return
	f.seek_end()
	f.store_line(text)
	f.close()

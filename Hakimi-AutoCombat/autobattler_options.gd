extends Node

signal setting_changed(setting_name, value, mod_name)

# Runtime option store for Hakimi-AutoCombat v4.0.
# Controlled strictly through dami-ModOptions UI (no keyboard toggle hotkeys).

var enable_autobattler: bool = true
const ENABLE_AUTOBATTLER_OPTION_NAME = "ENABLE_AUTOBATTLER"

var enable_autoshop: bool = false
const ENABLE_AUTOSHOP_OPTION_NAME = "ENABLE_AUTOSHOP"

var enable_hextech_dash: bool = true
const ENABLE_HEXTECH_DASH_OPTION_NAME = "ENABLE_HEXTECH_DASH"

var enable_mpc_2step: bool = true
const ENABLE_MPC_2STEP_OPTION_NAME = "ENABLE_MPC_2STEP"

var enable_astar_holes: bool = true
const ENABLE_ASTAR_HOLES_OPTION_NAME = "ENABLE_ASTAR_HOLES"

var enable_auto_trees: bool = true
const ENABLE_AUTO_TREES_OPTION_NAME = "ENABLE_AUTO_TREES"

var avoid_fruit_full_hp: bool = true
const AVOID_FRUIT_FULL_HP_OPTION_NAME = "AVOID_FRUIT_FULL_HP"

var enable_ai_visuals: bool = false
const ENABLE_AI_VISUALS_OPTION_NAME = "ENABLE_AI_VISUALS"

const EVOLUTION_AVOID = "Avoid"
const EVOLUTION_IGNORE = "Ignore"
const EVOLUTION_MUTATION = "Mutation path"
const EVOLUTION_MECHA = "Mecha path"
const EVOLUTION_AUTO = "Auto path"
const EVOLUTION_MODES = [EVOLUTION_AVOID, EVOLUTION_IGNORE, EVOLUTION_MUTATION, EVOLUTION_MECHA, EVOLUTION_AUTO]
var evolution_pickups: String = EVOLUTION_AVOID
const EVOLUTION_PICKUPS_OPTION_NAME = "EVOLUTION_PICKUPS"

const EVOLUTION_SEEK_DEFAULT = 15.0
var evolution_seek: float = EVOLUTION_SEEK_DEFAULT
const EVOLUTION_SEEK_OPTION_NAME = "EVOLUTION_SEEK"

var guard_dino_egg: bool = true
const GUARD_DINO_EGG_OPTION_NAME = "GUARD_DINO_EGG"

var enable_ai_marker: bool = true
const ENABLE_AI_MARKER_OPTION_NAME = "ENABLE_AI_MARKER"

var enable_smoothing: bool = true
const ENABLE_SMOOTHING_OPTION_NAME = "ENABLE_SMOOTHING"

var smoothing_speed: float = 1.0
const SMOOTHING_SPEED_OPTION_NAME = "SMOOTHING_SPEED"

var item_weight: float = 0.5
const ITEM_WEIGHT_OPTION_NAME = "ITEM_WEIGHT"

var projectile_weight: float = 2.0
const PROJECTILE_WEIGHT_OPTION_NAME = "PROJECTILE_WEIGHT"

var tree_weight: float = 2.0
const TREE_WEIGHT_OPTION_NAME = "TREE_WEIGHT"

var boss_weight: float = 3.0
const BOSS_WEIGHT_OPTION_NAME = "BOSS_WEIGHT"

var bumper_weight: float = 2.0
const BUMPER_WEIGHT_OPTION_NAME = "BUMPER_WEIGHT"

var egg_weight: float = 5.0
const EGG_WEIGHT_OPTION_NAME = "EGG_WEIGHT"

var bumper_distance: float = 300.0
const BUMPER_DISTANCE_OPTION_NAME = "BUMPER_DISTANCE"

var arb_overrides: Dictionary = {}
var decision_provider = null
var enable_autoplay_selection: bool = false

const MOD_NAME = "Hakimi-AutoCombat"
const CONFIG_FILENAME = "user://hakimi-autocombat-options.cfg"
const CONFIG_SECTION = "options"
const MAX_CONNECT_ATTEMPTS = 12

var _connect_attempts: int = 0
var _has_saved_cfg: bool = false


func get_provider():
	if decision_provider != null and is_instance_valid(decision_provider) \
			and decision_provider.has_method("decide"):
		return decision_provider
	return null


func ask_provider(kind: String, options: Array, ctx: Dictionary = {}) -> int:
	var p = get_provider()
	if p == null or options.empty():
		return -1
	var r = p.decide(kind, options, ctx)
	if r is GDScriptFunctionState:
		r = yield(r, "completed")
	if typeof(r) != TYPE_INT and typeof(r) != TYPE_REAL:
		return -1
	var idx = int(r)
	if idx < 0 or idx >= options.size():
		return -1
	return idx


static func best_by_advisor(options: Array) -> int:
	var best = -1
	var best_score = -1e18
	var tied = []
	for i in options.size():
		var meta = options[i].get("meta", {})
		if typeof(meta) == TYPE_DICTIONARY and meta.has("can_buy") and not bool(meta["can_buy"]):
			continue
		var sc = float(meta.get("advisor_score", 0.0))
		if sc > best_score:
			best_score = sc
			best = i
			tied = [i]
		elif sc == best_score:
			tied.push_back(i)
	if tied.size() > 1:
		return tied[randi() % tied.size()]
	return best


func _ready() -> void:
	reset_defaults()
	load_mod_options()
	_connect_modoptions()

	var startup_args = Utils.get_startup_arguments()
	for key in startup_args.keys():
		if key.begins_with("arb-"):
			arb_overrides[key.substr(4)] = float(startup_args[key])
	if startup_args.has("autoplay"):
		enable_autoplay_selection = true


func _modoptions_interface():
	var ml = get_node_or_null("/root/ModLoader")
	if ml == null or not ml.has_node("dami-ModOptions/ModsConfigInterface"):
		return null
	return ml.get_node("dami-ModOptions/ModsConfigInterface")


func _connect_modoptions() -> void:
	var iface = _modoptions_interface()
	if iface == null:
		_connect_attempts += 1
		if _connect_attempts <= MAX_CONNECT_ATTEMPTS and get_tree() != null:
			var retry_timer = get_tree().create_timer(0.25)
			retry_timer.connect("timeout", self, "_connect_modoptions")
		return

	if not _has_saved_cfg and iface.has_method("get_settings"):
		var s = iface.get_settings(MOD_NAME)
		if typeof(s) == TYPE_DICTIONARY:
			_apply_settings_dict(s)
	else:
		_push_all_to_modoptions(iface)

	if not iface.is_connected("setting_changed", self, "setting_changed"):
		var _e = iface.connect("setting_changed", self, "setting_changed")


func _apply_settings_dict(s: Dictionary) -> void:
	if s.has(ENABLE_AUTOBATTLER_OPTION_NAME):
		enable_autobattler = bool(s[ENABLE_AUTOBATTLER_OPTION_NAME])
	if s.has(ENABLE_AUTOSHOP_OPTION_NAME):
		enable_autoshop = bool(s[ENABLE_AUTOSHOP_OPTION_NAME])
	if s.has(ENABLE_HEXTECH_DASH_OPTION_NAME):
		enable_hextech_dash = bool(s[ENABLE_HEXTECH_DASH_OPTION_NAME])
	if s.has(ENABLE_MPC_2STEP_OPTION_NAME):
		enable_mpc_2step = bool(s[ENABLE_MPC_2STEP_OPTION_NAME])
	if s.has(ENABLE_ASTAR_HOLES_OPTION_NAME):
		enable_astar_holes = bool(s[ENABLE_ASTAR_HOLES_OPTION_NAME])
	if s.has(ENABLE_AUTO_TREES_OPTION_NAME):
		enable_auto_trees = bool(s[ENABLE_AUTO_TREES_OPTION_NAME])
	if s.has(AVOID_FRUIT_FULL_HP_OPTION_NAME):
		avoid_fruit_full_hp = bool(s[AVOID_FRUIT_FULL_HP_OPTION_NAME])
	if s.has(ENABLE_AI_VISUALS_OPTION_NAME):
		enable_ai_visuals = bool(s[ENABLE_AI_VISUALS_OPTION_NAME])
	if s.has(EVOLUTION_PICKUPS_OPTION_NAME):
		_set_evolution_pickups(s[EVOLUTION_PICKUPS_OPTION_NAME])
	if s.has(EVOLUTION_SEEK_OPTION_NAME):
		evolution_seek = max(float(s[EVOLUTION_SEEK_OPTION_NAME]), 0.0)
	if s.has(GUARD_DINO_EGG_OPTION_NAME):
		guard_dino_egg = bool(s[GUARD_DINO_EGG_OPTION_NAME])
	if s.has(ENABLE_AI_MARKER_OPTION_NAME):
		enable_ai_marker = bool(s[ENABLE_AI_MARKER_OPTION_NAME])
	if s.has(ENABLE_SMOOTHING_OPTION_NAME):
		enable_smoothing = bool(s[ENABLE_SMOOTHING_OPTION_NAME])


func _push_all_to_modoptions(iface) -> void:
	_sync_modoptions_value(iface, ENABLE_AUTOBATTLER_OPTION_NAME, enable_autobattler)
	_sync_modoptions_value(iface, ENABLE_AUTOSHOP_OPTION_NAME, enable_autoshop)
	_sync_modoptions_value(iface, ENABLE_HEXTECH_DASH_OPTION_NAME, enable_hextech_dash)
	_sync_modoptions_value(iface, ENABLE_MPC_2STEP_OPTION_NAME, enable_mpc_2step)
	_sync_modoptions_value(iface, ENABLE_ASTAR_HOLES_OPTION_NAME, enable_astar_holes)
	_sync_modoptions_value(iface, ENABLE_AUTO_TREES_OPTION_NAME, enable_auto_trees)
	_sync_modoptions_value(iface, AVOID_FRUIT_FULL_HP_OPTION_NAME, avoid_fruit_full_hp)
	_sync_modoptions_value(iface, ENABLE_AI_VISUALS_OPTION_NAME, enable_ai_visuals)
	_sync_modoptions_enum(iface, EVOLUTION_PICKUPS_OPTION_NAME, evolution_pickups)
	_sync_modoptions_value(iface, EVOLUTION_SEEK_OPTION_NAME, evolution_seek)
	_sync_modoptions_value(iface, GUARD_DINO_EGG_OPTION_NAME, guard_dino_egg)
	_sync_modoptions_value(iface, ENABLE_AI_MARKER_OPTION_NAME, enable_ai_marker)
	_sync_modoptions_value(iface, ENABLE_SMOOTHING_OPTION_NAME, enable_smoothing)


func _set_evolution_pickups(value) -> void:
	var s = str(value)
	if EVOLUTION_MODES.has(s):
		evolution_pickups = s


func _sync_modoptions_enum(iface, key: String, value) -> void:
	if iface == null or not ("mod_configs" in iface) or not iface.mod_configs.has(MOD_NAME):
		return
	if iface.mod_configs[MOD_NAME].has("enum_" + key):
		iface.mod_configs[MOD_NAME]["enum_" + key] = value
	if iface.mod_configs[MOD_NAME].has(key):
		iface.mod_configs[MOD_NAME][key] = value


func _sync_modoptions_value(iface, key: String, value) -> void:
	if iface == null or not ("mod_configs" in iface) or not iface.mod_configs.has(MOD_NAME):
		return
	if iface.mod_configs[MOD_NAME].has(key):
		iface.mod_configs[MOD_NAME][key] = value


func setting_changed(key: String, value, mod) -> void:
	if mod != MOD_NAME:
		return
	if key == ENABLE_AUTOBATTLER_OPTION_NAME:
		enable_autobattler = bool(value)
	elif key == ENABLE_AUTOSHOP_OPTION_NAME:
		enable_autoshop = bool(value)
	elif key == ENABLE_HEXTECH_DASH_OPTION_NAME:
		enable_hextech_dash = bool(value)
	elif key == ENABLE_MPC_2STEP_OPTION_NAME:
		enable_mpc_2step = bool(value)
	elif key == ENABLE_ASTAR_HOLES_OPTION_NAME:
		enable_astar_holes = bool(value)
	elif key == ENABLE_AUTO_TREES_OPTION_NAME:
		enable_auto_trees = bool(value)
	elif key == AVOID_FRUIT_FULL_HP_OPTION_NAME:
		avoid_fruit_full_hp = bool(value)
	elif key == ENABLE_AI_VISUALS_OPTION_NAME:
		enable_ai_visuals = bool(value)
	elif key == EVOLUTION_PICKUPS_OPTION_NAME:
		_set_evolution_pickups(value)
		_sync_modoptions_enum(_modoptions_interface(), key, evolution_pickups)
	elif key == EVOLUTION_SEEK_OPTION_NAME:
		evolution_seek = max(float(value), 0.0)
	elif key == GUARD_DINO_EGG_OPTION_NAME:
		guard_dino_egg = bool(value)
	elif key == ENABLE_AI_MARKER_OPTION_NAME:
		enable_ai_marker = bool(value)
	elif key == ENABLE_SMOOTHING_OPTION_NAME:
		enable_smoothing = bool(value)
	else:
		return
	save_configs()
	emit_signal("setting_changed", key, value, MOD_NAME)


func load_mod_options() -> void:
	var config = ConfigFile.new()
	if config.load(CONFIG_FILENAME) != OK:
		_has_saved_cfg = false
		return
	_has_saved_cfg = true
	enable_autobattler   = bool(config.get_value(CONFIG_SECTION, ENABLE_AUTOBATTLER_OPTION_NAME, true))
	enable_autoshop      = bool(config.get_value(CONFIG_SECTION, ENABLE_AUTOSHOP_OPTION_NAME, false))
	enable_hextech_dash  = bool(config.get_value(CONFIG_SECTION, ENABLE_HEXTECH_DASH_OPTION_NAME, true))
	enable_mpc_2step     = bool(config.get_value(CONFIG_SECTION, ENABLE_MPC_2STEP_OPTION_NAME, true))
	enable_astar_holes   = bool(config.get_value(CONFIG_SECTION, ENABLE_ASTAR_HOLES_OPTION_NAME, true))
	enable_auto_trees    = bool(config.get_value(CONFIG_SECTION, ENABLE_AUTO_TREES_OPTION_NAME, true))
	avoid_fruit_full_hp  = bool(config.get_value(CONFIG_SECTION, AVOID_FRUIT_FULL_HP_OPTION_NAME, true))
	enable_ai_visuals    = bool(config.get_value(CONFIG_SECTION, ENABLE_AI_VISUALS_OPTION_NAME, false))
	_set_evolution_pickups(config.get_value(CONFIG_SECTION, EVOLUTION_PICKUPS_OPTION_NAME, EVOLUTION_AVOID))
	evolution_seek       = max(float(config.get_value(CONFIG_SECTION, EVOLUTION_SEEK_OPTION_NAME, EVOLUTION_SEEK_DEFAULT)), 0.0)
	guard_dino_egg       = bool(config.get_value(CONFIG_SECTION, GUARD_DINO_EGG_OPTION_NAME, true))
	enable_ai_marker     = bool(config.get_value(CONFIG_SECTION, ENABLE_AI_MARKER_OPTION_NAME, true))
	enable_smoothing     = bool(config.get_value(CONFIG_SECTION, ENABLE_SMOOTHING_OPTION_NAME, true))
	smoothing_speed      = float(config.get_value(CONFIG_SECTION, SMOOTHING_SPEED_OPTION_NAME, 1.0))
	item_weight          = float(config.get_value(CONFIG_SECTION, ITEM_WEIGHT_OPTION_NAME, 0.5))
	projectile_weight    = float(config.get_value(CONFIG_SECTION, PROJECTILE_WEIGHT_OPTION_NAME, 2.0))
	tree_weight          = float(config.get_value(CONFIG_SECTION, TREE_WEIGHT_OPTION_NAME, 2.0))
	boss_weight          = float(config.get_value(CONFIG_SECTION, BOSS_WEIGHT_OPTION_NAME, 3.0))
	bumper_weight        = float(config.get_value(CONFIG_SECTION, BUMPER_WEIGHT_OPTION_NAME, 2.0))
	egg_weight           = float(config.get_value(CONFIG_SECTION, EGG_WEIGHT_OPTION_NAME, 5.0))
	bumper_distance      = float(config.get_value(CONFIG_SECTION, BUMPER_DISTANCE_OPTION_NAME, 300.0))


func save_configs() -> void:
	var config = ConfigFile.new()
	config.set_value(CONFIG_SECTION, ENABLE_AUTOBATTLER_OPTION_NAME, enable_autobattler)
	config.set_value(CONFIG_SECTION, ENABLE_AUTOSHOP_OPTION_NAME, enable_autoshop)
	config.set_value(CONFIG_SECTION, ENABLE_HEXTECH_DASH_OPTION_NAME, enable_hextech_dash)
	config.set_value(CONFIG_SECTION, ENABLE_MPC_2STEP_OPTION_NAME, enable_mpc_2step)
	config.set_value(CONFIG_SECTION, ENABLE_ASTAR_HOLES_OPTION_NAME, enable_astar_holes)
	config.set_value(CONFIG_SECTION, ENABLE_AUTO_TREES_OPTION_NAME, enable_auto_trees)
	config.set_value(CONFIG_SECTION, AVOID_FRUIT_FULL_HP_OPTION_NAME, avoid_fruit_full_hp)
	config.set_value(CONFIG_SECTION, ENABLE_AI_VISUALS_OPTION_NAME, enable_ai_visuals)
	config.set_value(CONFIG_SECTION, EVOLUTION_PICKUPS_OPTION_NAME, evolution_pickups)
	config.set_value(CONFIG_SECTION, EVOLUTION_SEEK_OPTION_NAME, evolution_seek)
	config.set_value(CONFIG_SECTION, GUARD_DINO_EGG_OPTION_NAME, guard_dino_egg)
	config.set_value(CONFIG_SECTION, ENABLE_AI_MARKER_OPTION_NAME, enable_ai_marker)
	config.set_value(CONFIG_SECTION, ENABLE_SMOOTHING_OPTION_NAME, enable_smoothing)
	config.set_value(CONFIG_SECTION, SMOOTHING_SPEED_OPTION_NAME, smoothing_speed)
	config.set_value(CONFIG_SECTION, ITEM_WEIGHT_OPTION_NAME, item_weight)
	config.set_value(CONFIG_SECTION, PROJECTILE_WEIGHT_OPTION_NAME, projectile_weight)
	config.set_value(CONFIG_SECTION, TREE_WEIGHT_OPTION_NAME, tree_weight)
	config.set_value(CONFIG_SECTION, BOSS_WEIGHT_OPTION_NAME, boss_weight)
	config.set_value(CONFIG_SECTION, BUMPER_WEIGHT_OPTION_NAME, bumper_weight)
	config.set_value(CONFIG_SECTION, EGG_WEIGHT_OPTION_NAME, egg_weight)
	config.set_value(CONFIG_SECTION, BUMPER_DISTANCE_OPTION_NAME, bumper_distance)
	config.save(CONFIG_FILENAME)
	_has_saved_cfg = true


func reset_defaults() -> void:
	enable_autobattler = true
	enable_autoshop = false
	enable_hextech_dash = true
	enable_mpc_2step = true
	enable_astar_holes = true
	enable_auto_trees = true
	avoid_fruit_full_hp = true
	enable_ai_visuals = false
	evolution_pickups = EVOLUTION_AVOID
	evolution_seek = EVOLUTION_SEEK_DEFAULT
	guard_dino_egg = true
	enable_ai_marker = true
	enable_smoothing = true

	smoothing_speed = 1.0
	item_weight = 0.5
	projectile_weight = 2.0
	tree_weight = 2.0
	boss_weight = 3.0
	bumper_weight = 2.0
	egg_weight = 5.0
	bumper_distance = 300.0

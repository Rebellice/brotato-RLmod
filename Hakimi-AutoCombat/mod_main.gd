extends Node

const MOD_DIR = "Hakimi-AutoCombat/"
const LOG_NAME = "Hakimi-AutoCombat"
const HakimiOptionsScript = preload("res://mods-unpacked/Hakimi-AutoCombat/autobattler_options.gd")
const MLBridgeScript = preload("res://mods-unpacked/Hakimi-AutoCombat/ml/ml_bridge.gd")

const NO_TEXTURES_PCK = "C:/XboxGames/Brotato/mods-src/Hakimi-ML/no_textures.pck"

var dir = ""
var ext_dir = ""


func _maybe_load_no_textures_pack() -> void:
	for raw_arg in OS.get_cmdline_args():
		var s = str(raw_arg).strip_edges().to_lower()
		if s == "--ml-headless=1" or s == "--ml-headless" or s == "--ml_headless=1" or s == "--ml_headless":
			var f = File.new()
			if f.file_exists(NO_TEXTURES_PCK):
				var ok = ProjectSettings.load_resource_pack(NO_TEXTURES_PCK, true)
				print("BOTLOG ML no_textures_pck loaded=%s" % str(ok))
			return


func _init():
	_maybe_load_no_textures_pack()
	dir = ModLoaderMod.get_unpacked_dir() + MOD_DIR
	ext_dir = dir + "extensions/"

	ModLoaderMod.install_script_extension(ext_dir + "main.gd")
	ModLoaderMod.install_script_extension(ext_dir + "entities/units/movement_behaviors/player_movement_behavior.gd")
	ModLoaderMod.install_script_extension(ext_dir + "entities/units/player/player.gd")

	ModLoaderMod.install_script_extension(ext_dir + "singletons/coop_service.gd")
	ModLoaderMod.install_script_extension(ext_dir + "singletons/input_service.gd")
	ModLoaderMod.install_script_extension(ext_dir + "singletons/cursor_manager.gd")
	ModLoaderMod.install_script_extension(ext_dir + "singletons/progress_data.gd")
	ModLoaderMod.install_script_extension(ext_dir + "singletons/run_data.gd")

	ModLoaderMod.install_script_extension(ext_dir + "ui/menus/global/focus_emulator.gd")
	ModLoaderMod.install_script_extension(ext_dir + "ui/menus/global/popup_manager.gd")
	ModLoaderMod.install_script_extension(ext_dir + "ui/menus/ingame/upgrades_ui.gd")
	ModLoaderMod.install_script_extension(ext_dir + "ui/menus/pages/main_menu.gd")
	ModLoaderMod.install_script_extension(ext_dir + "ui/menus/run/coop_join_panel.gd")
	ModLoaderMod.install_script_extension(ext_dir + "ui/menus/run/character_selection.gd")
	ModLoaderMod.install_script_extension(ext_dir + "ui/menus/run/difficulty_selection/difficulty_selection.gd")
	ModLoaderMod.install_script_extension(ext_dir + "ui/menus/run/weapon_selection.gd")

	_register_zh_translations()
	call_deferred("_install_late_extensions")


func _ready() -> void:
	var root = get_node_or_null("/root")
	if root != null and not root.has_node("HakimiAutobattlerOptions"):
		var options_node = HakimiOptionsScript.new()
		options_node.set_name("HakimiAutobattlerOptions")
		root.call_deferred("add_child", options_node)
	if root != null and not root.has_node("HakimiMLBridge"):
		var ml_bridge = MLBridgeScript.new()
		ml_bridge.set_name("HakimiMLBridge")
		root.call_deferred("add_child", ml_bridge)
	ModLoaderLog.info("Hakimi-AutoCombat v4.0.0 ready (Pasha Fusion + Online Compat + Hextech/MPC/A*)", LOG_NAME)


# Brotato base_shop.gd uses autoload-dependent type inference; defer install until autoloads exist.
func _install_late_extensions() -> void:
	ModLoaderMod.install_script_extension(ext_dir + "ui/menus/shop/base_shop.gd")


func _register_zh_translations() -> void:
	var locales = ["zh", "zh_CN", "zh_SG", "zh_TW"]
	var cur_locale = TranslationServer.get_locale()
	if cur_locale != "" and not locales.has(cur_locale) and cur_locale.begins_with("zh"):
		locales.push_back(cur_locale)

	var msgs = {
		"ENABLE_AUTOBATTLER": "启用自动战斗（总开关）",
		"ENABLE_AUTOSHOP": "自动商店与升级",
		"ENABLE_HEXTECH_DASH": "海克斯主动闪避（越坑/穿弹）",
		"ENABLE_MPC_2STEP": "两段折线躲弹（MPC）",
		"ENABLE_ASTAR_HOLES": "A* 坑洞绕行寻路",
		"ENABLE_AUTO_TREES": "全角色主动砍树",
		"AVOID_FRUIT_FULL_HP": "满血避开回血果实",
		"ENUM_EVOLUTION_PICKUPS_OPTIONS": "进化果实策略",
		"EVOLUTION_PICKUPS": "进化果实策略",
		"EVOLUTION_SEEK": "进化果实吸引强度",
		"GUARD_DINO_EGG": "守护恐龙蛋",
		"ENABLE_AI_MARKER": "显示 AI 托管图标",
		"ENABLE_SMOOTHING": "镜头平滑跟随",
		"ENABLE_AI_VISUALS": "显示 AI 调试辅助线",
		"Avoid": "全部避开",
		"Ignore": "忽略",
		"Mutation path": "异变路线",
		"Mecha path": "机甲路线",
		"Auto path": "自动选择"
	}

	for loc in locales:
		var t = Translation.new()
		t.locale = loc
		for k in msgs.keys():
			t.add_message(k, msgs[k])
		TranslationServer.add_translation(t)

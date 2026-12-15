extends "res://ui/menus/run/weapon_selection.gd"
# Mouse-driven co-op weapon selection, matching the character screen (shared logic
# in coop_mouse_select.gd):
#   * Click a player's panel to make that slot active (outlined in its color).
#   * Click a weapon in a player's inventory to pick it for them.
# The weapon screen has one inventory PER player with element signals bound to the
# inventory index, so a mouse pick routes to that column's player.
#
# It also keeps CoopService.listening_for_inputs true: the character screen runs
# with it on, but the weapon screen leaves it off, which makes each
# FocusEmulator._input swallow every mouse click before the weapon buttons or this
# node ever see it. It flips false naturally once all slots have picked.

const Coop = preload("res://mods-unpacked/Hakimi-AutoCombat/extensions/ui/menus/run/coop_mouse_select.gd")
const OnlineCompat = preload("res://mods-unpacked/Hakimi-AutoCombat/online_compat.gd")
const ShopAdvisor = preload("res://mods-unpacked/Hakimi-AutoCombat/shopping/shop_advisor.gd")

var _active_outline = null


func _ready() -> void:
	_active_outline = Coop.make_outline()
	add_child(_active_outline)
	if OnlineCompat.is_online(self):
		return
	Coop.enable_mouse_grid(self, RunData.is_coop_run)
	if RunData.is_coop_run:
		CoopService.listening_for_inputs = true
	call_deferred("_autoplay_select")


func _input(event: InputEvent) -> void:
	._input(event)
	if OnlineCompat.is_online(self):
		return
	if Coop.try_panel_click(self, event):
		get_tree().set_input_as_handled()


func _process(delta: float) -> void:
	._process(delta)
	if OnlineCompat.is_online(self):
		if _active_outline != null:
			_active_outline.visible = false
		return
	Coop.update_outline(self, _active_outline)
	if RunData.is_coop_run and not _all_selected():
		CoopService.listening_for_inputs = true


func _all_selected() -> bool:
	for i in range(RunData.get_player_count()):
		if not _has_player_selected[i]:
			return false
	return true


func _set_base_ui_player_count(count: int, is_coop_run: bool, initialize: bool = false) -> void:
	._set_base_ui_player_count(count, is_coop_run, initialize)
	Coop.enable_mouse_grid(self, is_coop_run)


func _on_element_pressed(element: InventoryElement, inventory_player_index: int) -> void:
	Coop.route_to(element, inventory_player_index)
	._on_element_pressed(element, inventory_player_index)


func _on_element_focused(element: InventoryElement, inventory_player_index: int, displayPanelData: bool = true) -> void:
	# With bots present, a hover must not wipe an already-confirmed weapon: the base
	# focus handler unconditionally nulls _player_weapons[pi] and clears the selection.
	# Skip it for a slot that has already chosen -- a click still changes the pick.
	if Coop.only_p1_is_human():
		var pi = FocusEmulatorSignal.get_player_index(element)
		if pi >= 0 and pi < _player_weapons.size():
			# 1.2 keeps a list of picks per slot (empty until one is made); older builds a
			# single weapon or null.
			var held = _player_weapons[pi]
			if held != null and not (held is Array and held.empty()):
				return
	Coop.route_to(element, inventory_player_index)
	._on_element_focused(element, inventory_player_index, displayPanelData)


# --- Hands-off selection (enable_autoplay_selection) -----------------------------------------
# Deferred from _ready, after a short stabilisation. Options are the unlocked elements of the
# first inventory; a registered decision provider (chat votes) picks, else random.
const AUTOPLAY_WAIT = 1.0
var _autoplay_done = false


func _autoplay_enabled() -> bool:
	if OnlineCompat.is_online(self):
		return false
	var opts = get_node_or_null("/root/HakimiAutobattlerOptions")
	return opts != null and opts.enable_autobattler and ("enable_autoplay_selection" in opts) \
			and opts.enable_autoplay_selection


func _autoplay_elements(inv_index: int) -> Array:
	var out = []
	var invs = _get_inventories()
	if inv_index >= invs.size() or invs[inv_index] == null:
		return out
	for el in invs[inv_index].get_children():
		if not (el is InventoryElement) or el.is_random or el.is_special or el.item == null:
			continue
		if ("is_locked" in el) and el.is_locked:
			continue
		if ("disabled" in el) and el.disabled:
			continue
		out.push_back(el)
	return out


func _autoplay_select() -> void:
	if _autoplay_done or not _autoplay_enabled():
		return
	_autoplay_done = true
	yield(get_tree().create_timer(AUTOPLAY_WAIT), "timeout")
	if not is_inside_tree():
		return
	var pi = 0
	if pi < _has_player_selected.size() and _has_player_selected[pi]:
		return
	var els = _autoplay_elements(pi)
	if els.empty():
		return
	var ch = RunData.get_player_character(pi)
	var char_id = str(ch.my_id) if (ch != null and ("my_id" in ch)) else ""
	var plan = ShopAdvisor.get_plan(char_id)
	var options = []
	for el in els:
		var wsc = float(ShopAdvisor.score_weapon(el.item, plan, pi)) if (el.item is WeaponData) else 0.0
		var wid = str(el.item.weapon_id) if (el.item is WeaponData and ("weapon_id" in el.item)) else str(el.item.my_id)
		var wtype = ShopAdvisor.weapon_type_str(el.item) if (el.item is WeaponData) else ""
		var wsets: Array = []
		if (el.item is WeaponData) and ("sets" in el.item) and el.item.sets != null:
			for s in el.item.sets:
				if s != null and ("my_id" in s):
					wsets.push_back(str(s.my_id))
				elif s != null:
					wsets.push_back(str(s))
		options.push_back({"id": str(el.item.my_id), "label": tr(el.item.name),
			"icon": {"game": "brotato", "kind": "weapon", "id": str(el.item.my_id)},
			"meta": {"advisor_score": wsc, "weapon_id": wid, "type": wtype, "sets": wsets}})
	var opts = get_node_or_null("/root/HakimiAutobattlerOptions")
	var choice = opts.ask_provider("weapon", options, {"player": pi, "character_id": char_id, "title": "Pick a starting weapon"})
	if choice is GDScriptFunctionState:
		choice = yield(choice, "completed")
	if not is_inside_tree() or (pi < _has_player_selected.size() and _has_player_selected[pi]):
		return
	if choice < 0 or choice >= els.size():
		choice = opts.best_by_advisor(options)
	var el = els[choice]
	if not is_instance_valid(el):
		return
	print("BOTLOG AUTOPLAY weapon=%s" % str(el.item.my_id))
	_on_element_focused(el, pi)
	_on_element_pressed(el, pi)
	# 1.2: a character with extra starting weapon choices (Survivor picks two) is not done
	# after one press. Press again (the same weapon may be picked twice) until the slot is
	# selected. No focus call here: focusing takes the last pick back.
	var extra = 0
	while extra < 4 and pi < _has_player_selected.size() and not _has_player_selected[pi]:
		extra += 1
		_on_element_pressed(el, pi)

extends "res://ui/menus/run/character_selection.gd"
# Mouse-driven co-op character selection (shared logic in coop_mouse_select.gd):
#   * Click a player's panel to make that slot active (outlined in its color).
#   * Click a character in the grid to pick it for the active slot.
#   * Each bot slot's panel carries its own AUTO-SHOP toggle (shopping + level-ups),
#     bound to CoopService.autoshop_by_index[slot], default on.

const Coop = preload("res://mods-unpacked/Hakimi-AutoCombat/extensions/ui/menus/run/coop_mouse_select.gd")
const OnlineCompat = preload("res://mods-unpacked/Hakimi-AutoCombat/online_compat.gd")

var _active_outline = null
var _panel_toggles: Array = []   # one AUTO-SHOP CheckButton per panel/slot


func _ready() -> void:
	_active_outline = Coop.make_outline()
	add_child(_active_outline)
	_build_panel_toggles()
	if not CoopService.is_connected("connected_players_updated", self, "_on_players_updated_autoshop"):
		var _e = CoopService.connect("connected_players_updated", self, "_on_players_updated_autoshop")
	_refresh_panel_toggles()
	call_deferred("_autoplay_select")


func _input(event: InputEvent) -> void:
	._input(event)
	# Select the player whose panel was clicked, but do NOT consume the event -- the
	# panel now hosts an AUTO-SHOP CheckButton that must still receive the click.
	if not OnlineCompat.is_online(self):
		Coop.try_panel_click(self, event)


func _process(delta: float) -> void:
	._process(delta)
	Coop.update_outline(self, _active_outline)


func _set_base_ui_player_count(count: int, is_coop_run: bool, initialize: bool = false) -> void:
	._set_base_ui_player_count(count, is_coop_run, initialize)
	Coop.enable_mouse_grid(self, is_coop_run)
	_refresh_panel_toggles()


func _on_element_pressed(element: InventoryElement, _inventory_player_index: int) -> void:
	Coop.route_to(element, CoopService.current_player_index)
	._on_element_pressed(element, _inventory_player_index)


func _on_element_focused(element: InventoryElement, inventory_player_index: int, displayPanelData: bool = true) -> void:
	# With bots present, don't let a hover disturb an already-confirmed character (a
	# click still changes it). The base clears only when nothing is confirmed, but
	# skip it outright here so the confirmed slot's highlight/panel stay put.
	if Coop.only_p1_is_human():
		var pi = FocusEmulatorSignal.get_player_index(element)
		if pi >= 0 and pi < _player_characters.size() and _player_characters[pi] != null:
			return
	Coop.route_to(element, CoopService.current_player_index)
	._on_element_focused(element, inventory_player_index, displayPanelData)


# --- Per-bot AUTO-SHOP toggle, hosted inside each player's panel --------------

func _build_panel_toggles() -> void:
	if not _panel_toggles.empty():
		return
	var panels = _get_panels()
	for i in range(panels.size()):
		var toggle = _make_toggle(i)
		_panel_toggles.append(toggle)
		var panel = panels[i]
		if toggle == null or panel == null:
			continue
		# Drop a labeled row into the panel's content column, at the top so it never
		# fights the character visual (which expands to fill the rest). The row's
		# visibility is what we show/hide; the switch inside stays visible.
		var host = panel.get_node("vboxContainer") if panel.has_node("vboxContainer") else panel
		var row = HBoxContainer.new()
		row.alignment = BoxContainer.ALIGN_CENTER
		row.visible = false
		var label = Label.new()
		label.text = "自动商店"
		row.add_child(label)
		row.add_child(toggle)
		host.add_child(row)
		host.move_child(row, 0)


func _make_toggle(slot: int) -> CheckButton:
	var toggle = CheckButton.new()
	toggle.focus_mode = Control.FOCUS_NONE   # keep it out of the co-op focus chain
	toggle.size_flags_vertical = Control.SIZE_SHRINK_CENTER
	var _e = toggle.connect("toggled", self, "_on_panel_toggle_toggled", [slot])
	return toggle


func _on_players_updated_autoshop(_connected_players) -> void:
	_refresh_panel_toggles()


# Show the toggle only on connected bot slots, reflecting the slot's setting.
func _refresh_panel_toggles() -> void:
	var online = OnlineCompat.is_online(self)
	var count = RunData.get_player_count()
	for i in range(_panel_toggles.size()):
		var toggle = _panel_toggles[i]
		if toggle == null:
			continue
		if online:
			if toggle.get_parent() != null:
				toggle.get_parent().visible = false
			continue
		var is_bot = i < CoopService.is_bot_by_index.size() and CoopService.is_bot_by_index[i]
		var show = RunData.is_coop_run and is_bot and i < count
		if toggle.get_parent() != null:
			toggle.get_parent().visible = show   # the labeled row
		if show and i < CoopService.autoshop_by_index.size():
			toggle.pressed = CoopService.autoshop_by_index[i]


func _on_panel_toggle_toggled(button_pressed: bool, slot: int) -> void:
	if slot < CoopService.autoshop_by_index.size():
		CoopService.autoshop_by_index[slot] = button_pressed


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
	var els = _autoplay_elements(0)
	if els.empty():
		return
	var options = []
	for el in els:
		options.push_back({"id": str(el.item.my_id), "label": tr(el.item.name),
			"icon": {"game": "brotato", "kind": "character", "id": str(el.item.my_id)},
			"meta": {"advisor_score": 0.0}})
	var opts = get_node_or_null("/root/HakimiAutobattlerOptions")
	var choice = opts.ask_provider("character", options, {"player": pi, "title": "Pick a character"})
	if choice is GDScriptFunctionState:
		choice = yield(choice, "completed")
	if not is_inside_tree() or (pi < _has_player_selected.size() and _has_player_selected[pi]):
		return
	if choice < 0 or choice >= els.size():
		var bridge = get_node_or_null("/root/HakimiMLBridge")
		if bridge != null and ("_target_chars" in bridge) and bridge._target_chars is Array and not bridge._target_chars.empty():
			var targets = bridge._target_chars
			var pick_id = str(targets[randi() % targets.size()])
			for ti in range(options.size()):
				if str(options[ti].get("id", "")) == pick_id:
					choice = ti
					break
		if choice < 0 or choice >= els.size():
			choice = opts.best_by_advisor(options)
	var el = els[choice]
	if not is_instance_valid(el):
		return
	print("BOTLOG AUTOPLAY character=%s" % str(el.item.my_id))
	# _set_selected_element only flags the slot; the character used at run start is
	# _player_characters[pi], which only a real press fills. Mirror the press.
	_on_element_focused(el, pi)
	_player_characters[pi] = el.item
	_set_selected_element(pi)

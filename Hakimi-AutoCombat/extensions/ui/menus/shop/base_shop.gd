extends "res://ui/menus/shop/base_shop.gd"
# Automatic shopping for the AutoBattler bot. When the bot is enabled, on shop
# entry it scores the offering with ShopAdvisor and buys / rerolls / leaves the
# shop on its own. Gated by AutobattlerOptions.enable_autobattler so ordinary
# human runs are completely untouched.

const ShopAdvisor = preload("res://mods-unpacked/Hakimi-AutoCombat/shopping/shop_advisor.gd")
const Coop = preload("res://mods-unpacked/Hakimi-AutoCombat/extensions/ui/menus/run/coop_mouse_select.gd")
const OnlineCompat = preload("res://mods-unpacked/Hakimi-AutoCombat/online_compat.gd")
const MLStateSerializer = preload("res://mods-unpacked/Hakimi-AutoCombat/ml/state_serializer.gd")

const SETUP_WAIT = 0.35   # let _ready() finish populating the offering + UI
const BUY_WAIT = 0.09     # container enforces a 0.05s buy lockout; clear it
const REROLL_WAIT = 0.12
const GO_WAIT = 0.15
const MAX_ACTIONS = 250   # hard stop against any pathological loop (buys + rerolls, incl. surplus-spend)
const LOCK_MIN_SCORE = 28.0  # only save for a weapon at least this good (tier 2+ on-plan, or a combine)
const LOCK_REACH = 70        # only save if its price is within ~one wave's income of current gold
const SURPLUS_KEEP = 120     # spend_surplus: keep rerolling while gold stays above this
const SURPLUS_MAX_REROLLS = 45  # spend_surplus: hard cap on total rerolls per shop
const HUNT_KEEP = 30         # reroll-to-find (prefer_weapons): keep at least this much gold to buy the weapon once found (30 surfaced tasers + a taser_4 win; 60 was too passive to find any)
const HUNT_MAX_REROLLS = 15  # reroll-to-find: hard cap on hunt rerolls per shop
const DEMON_HP_FLOOR = 30    # hp_shop (Demon): never shop max HP below this (a 1-HP Demon dies on wave start)
# Primal Dread. Droid's materials ARE its health, so the shop must leave a health bar behind.
const DROID_HP_FLOOR_BASE = 20
const DROID_HP_FLOOR_PER_WAVE = 5
const DROID_HP_KEEP_RATIO = 0.4
const MAX_DISMANTLES = 2       # mecha weapons scrapped for parts per shop visit
const MAX_MECA_UPGRADES = 12   # meca-part upgrades per shop visit
const VOTE_MAX_ROUNDS = 60   # provider-driven shop: buy/reroll rounds before forcing GO
const VOTE_EXTRA_REROLLS = 3 # provider may reroll a little past the plan's max_rerolls

var _focus_outline = null
var _prev_ban_cur = -1   # last slot whose ban buttons were restored on TAB focus change
var _bt_ready_done = false   # this extension's _ready must add its own setup only once per instance
var _auto_shop_running = false

func _ready() -> void:
	# Do NOT call ._ready() here. ModLoader dispatches the base BaseShop._ready()
	# independently of this extension: by the time this runs, every base signal is
	# already connected (verified -- all the base connects report "already connected"
	# the instant this method is entered, before any ._ready() call). Calling ._ready()
	# again was therefore a redundant SECOND connect pass that double-wired every base
	# signal. The doubled ItemPopup.item_combine_button_pressed -> _on_item_combine_button_pressed
	# meant a single combine click ran _combine_weapon TWICE: the first call frees the
	# combined weapon's inventory element, the second then operates on that freed element
	# -> the deterministic, backtrace-less use-after-free crash on combine in a bot run.
	# Combining is a base action; the bot only exposed this by driving the shop. This method
	# now adds ONLY the mod's own setup on top of the base's already-complete wiring.
	if _bt_ready_done:
		return
	_bt_ready_done = true
	Coop.keep_mouse_enabled()
	if Coop.only_p1_is_human():
		# Start each shop on the human's own panel; TAB cycles to a bot's shop.
		CoopService.current_player_index = 0
		_focus_outline = Coop.make_outline()
		add_child(_focus_outline)
	var opts_node = get_node_or_null("/root/HakimiAutobattlerOptions")
	if opts_node != null and not opts_node.is_connected("setting_changed", self, "_on_hakimi_option_changed"):
		opts_node.connect("setting_changed", self, "_on_hakimi_option_changed")
	if _any_autoshop() and not _auto_shop_running:
		call_deferred("_auto_shop")


func _on_hakimi_option_changed(_key, _value, _mod) -> void:
	if _any_autoshop() and not _auto_shop_running and is_inside_tree():
		call_deferred("_auto_shop")

# The co-op shop container (panel) for slot pi, or null. _get_coop_player_container
# is CoopShop-only, so invoke it dynamically to satisfy the BaseShop parser.
func _shop_panel(pi):
	if not has_method("_get_coop_player_container"):
		return null
	return call("_get_coop_player_container", pi)

# The shop enters with CoopService.listening_for_inputs = false, which makes the
# FocusEmulators swallow the human's mouse clicks. Hold it true (when a lone human
# is commanding bots) so buy / reroll / go and owned-gear clicks work by mouse.
func _process(_delta: float) -> void:
	if OnlineCompat.is_online(self):
		if _focus_outline != null:
			_focus_outline.visible = false
		return
	Coop.keep_mouse_enabled()
	# Outline the TAB-focused player's shop panel. current_player_index (set by TAB,
	# CoopService._input) is the slot the human's mouse + keyboard drive; the base
	# FocusEmulators already process that slot, so no pin is needed here anymore.
	if _focus_outline != null:
		var pi = CoopService.current_player_index
		Coop.update_outline_panel(_focus_outline, _shop_panel(pi), pi)
	# Suppress the cross-player ban flicker at the source. The device-7 remap can
	# fire a non-focused player's ban button (banning their selected item; the
	# on_shop_item_banned guard then undoes it -- a visible blip). A disabled ban
	# button makes _on_BanButton_button_down early-return, so keep every non-focused
	# player's ban buttons disabled. The focused slot keeps the base's own handling
	# (so the human can still ban there); bots auto-ban via _apply_bans, which calls
	# the container directly and never touches these buttons.
	if Coop.only_p1_is_human():
		var cur = CoopService.current_player_index
		# On a TAB focus change, restore the newly-focused player's ban buttons (they
		# were held disabled while another slot was focused) via the base's own logic.
		if cur != _prev_ban_cur:
			_prev_ban_cur = cur
			var ccont = _get_shop_items_container(cur)
			if ccont != null:
				for cit in ccont._shop_items:
					if cit != null and is_instance_valid(cit) and cit.has_method("manage_ban_button_visibility"):
						cit.manage_ban_button_visibility()
		for p in range(RunData.get_player_count()):
			if p == cur:
				continue
			var cont = _get_shop_items_container(p)
			if cont == null:
				continue
			for it in cont._shop_items:
				if it != null and is_instance_valid(it) and ("_ban_button" in it) and it._ban_button != null:
					it._ban_button.disabled = true

# The shop's buy / reroll / go buttons are plain Buttons that do NOT receive the
# GUI click in co-op even with listening_for_inputs held true. Route the mouse to
# the item / button under the cursor directly (same hit-test as the level-up
# screen): motion drives hover (item popup + highlight), a left-click buys / rerolls
# / goes. Only for the lone human (slot 0); bots shop via _auto_shop_player.
var _shop_hover_item = null
func _input(event: InputEvent) -> void:
	if OnlineCompat.is_online(self):
		._input(event)
		return
	# Solo 'e'-lock fix: do NOT forward the ui_select press to the base _input. BaseShop's
	# lock-on-select code is dead in vanilla solo (Shop._input never calls super); this
	# extension's wrapper was resurrecting it, and it double-toggled against the scene's
	# own native lock handler -- lock+unlock on every press, i.e. 'e' appeared dead while
	# mouse-clicking the lock button (single toggle) worked. Step aside WITHOUT consuming,
	# so the native handler stays the one and only lock path, exactly like an unmodded game.
	if not RunData.is_coop_run and event is InputEventKey and event.pressed and not event.echo \
			and event.is_action_pressed("ui_select"):
		return
	# TAB cycles the active player. Intercept it BEFORE the base _input (the shop's
	# carousel / focus navigation consumes TAB before the CoopService global handler).
	if Coop.only_p1_is_human() and event is InputEventKey and event.pressed \
			and not event.echo and event.scancode == KEY_TAB:
		var before = CoopService.current_player_index
		Coop.cycle_focus()
		if CoopService.current_player_index != before:
			get_tree().set_input_as_handled()
		return
	# Coop-ban scoping. The base _input loop drives the ban on EVERY player whose
	# is_player_ui_coop_ban_pressed is true, and the device-7 remap makes that true
	# for all players from one key -- so a ban press starts the ban on every focused
	# item at once (every open ban dialog fires). Handle the ban ONLY for the TAB-
	# focused player and consume it, so the base loop never bans the others.
	if Coop.only_p1_is_human():
		var bpi = CoopService.current_player_index
		if bpi >= 0 and bpi < RunData.get_player_count():
			if Utils.is_player_ui_coop_ban_pressed(event, bpi):
				_shop_ban_press(bpi)
				get_tree().set_input_as_handled()
				return
			if Utils.is_player_ui_coop_ban_released(event, bpi):
				_shop_ban_release(bpi)
				get_tree().set_input_as_handled()
				return
	._input(event)
	if not Coop.only_p1_is_human():
		# Plain solo: nothing more to do -- 'e' locking is handled by the scene's own native
		# path (this wrapper steps aside for ui_select above), and the FocusEmulator is held
		# dormant (see focus_emulator.gd), so input behaves exactly like an unmodded game.
		return
	# Act on the TAB-focused player's shop region (their items/buttons are hit-tested
	# under the cursor). Defaults to slot 0 (the human) until TAB cycles.
	var pi = CoopService.current_player_index
	if pi < 0 or pi >= RunData.get_player_count():
		pi = 0
	# When the owned-gear actions popup is OPEN (its cancel button is showing --
	# buttons_enabled is always true in the scene, so gate on real visibility),
	# its combine / discard / cancel buttons take the mouse.
	var popup = _get_item_popup(pi)
	if popup != null and popup._cancel_button != null and popup._cancel_button.is_visible_in_tree():
		_handle_shop_popup(popup, event)
		return
	if pi < _player_pressed_go_button.size() and _player_pressed_go_button[pi]:
		return   # this slot already pressed GO -- done shopping
	if event is InputEventMouseMotion:
		_update_shop_hover(pi)
		return
	# Lock ('e' / ui_select) the hovered item for the TAB-focused player. In co-op the base
	# loop's is_player_select_pressed uses the shared device-7 "ui_select_7" action, which
	# the physical 'e' never fires, so the base never locks here -- drive it ourselves.
	if event is InputEventKey and event.pressed and not event.echo and event.is_action_pressed("ui_select"):
		_shop_lock_hovered(pi)
		return
	# Space / ui_accept opens the actions popup on the hovered OWNED weapon/item --
	# the device-specific ui_accept never fires for the remapped keyboard slot, so
	# press the hovered gear element ourselves (its press emits element_pressed,
	# which the popup manager routes to the actions handler).
	if event is InputEventKey and event.pressed and not event.echo and event.is_action_pressed("ui_accept"):
		if _shop_hover_item != null and is_instance_valid(_shop_hover_item) and _shop_hover_item is InventoryElement:
			_shop_hover_item._on_InventoryElement_pressed()
			get_tree().set_input_as_handled()
		return
	if not (event is InputEventMouseButton and event.pressed and event.button_index == BUTTON_LEFT):
		return
	var mouse = get_global_mouse_position()
	# Tab arrows: switch the carousel between the shop and the character stats.
	var car = _shop_carousel(pi)
	if car != null:
		if _shop_hit(car.arrow_left, mouse):
			car.index = car.index - 1
			get_tree().set_input_as_handled()
			return
		if _shop_hit(car.arrow_right, mouse):
			car.index = car.index + 1
			get_tree().set_input_as_handled()
			return
	# Buy the shop item under the cursor.
	var over = _shop_item_at(pi, mouse)
	if over != null:
		_get_shop_items_container(pi).on_shop_item_buy_button_pressed(over)
		get_tree().set_input_as_handled()
		return
	# Reroll / Go.
	if _shop_hit(_get_reroll_button(pi), mouse):
		_on_RerollButton_pressed(pi)
		get_tree().set_input_as_handled()
		return
	if _shop_hit(_get_go_button(pi), mouse):
		_on_GoButton_pressed(pi)
		get_tree().set_input_as_handled()

# Toggle the lock on the shop item under the cursor (or the focused one).
func _shop_lock_hovered(pi) -> void:
	var target = _shop_item_at(pi, get_global_mouse_position())
	if target == null and pi < _focused_shop_item.size():
		target = _focused_shop_item[pi]
	if target == null or not is_instance_valid(target) or target.item_data == null:
		return
	if not target.item_data.is_lockable or RunData.get_player_effect_bool(Keys.disable_item_locking_hash, pi):
		return
	target.change_lock_status(not target.locked)
	get_tree().set_input_as_handled()

# Drive the ban press / release on ONLY player pi's focused shop item, mirroring
# the base _input loop's conditions -- so the human's single ban key bans just the
# TAB-focused player, never every player's focused item at once.
func _shop_ban_target(pi):
	if pi < 0 or pi >= _focused_shop_item.size():
		return null
	var item = _focused_shop_item[pi]
	if item == null or not is_instance_valid(item) or item.item_data == null or item.item_data is WeaponData:
		return null
	var pdata = RunData.players_data[pi]
	if pdata.remaining_ban_token <= 0 or pdata.banned_items.has(item.item_data.my_id_hash):
		return null
	return item

func _shop_ban_press(pi) -> void:
	if not ChallengeService.is_challenge_completed(ChallengeService.chal_banned_items_hash) \
			or not RunData.is_ban_active_in_current_run():
		return
	# Cancel any ban HOLD still filling on another player before starting this one.
	# The device-7 remap lets a single key start a hold on any focused item; if one
	# was left open on a different player it would complete on its own (a second
	# ban). Clearing ban_button_presed stops that fill loop WITHOUT banning.
	for other in range(RunData.get_player_count()):
		if other != pi and other < _focused_shop_item.size():
			var oitem = _focused_shop_item[other]
			if oitem != null and is_instance_valid(oitem) and ("ban_button_presed" in oitem) and oitem.ban_button_presed:
				oitem.ban_button_presed = false
	var item = _shop_ban_target(pi)
	if item != null:
		item._on_BanButton_button_down()

func _shop_ban_release(pi) -> void:
	var item = _shop_ban_target(pi)
	if item != null:
		item._release_BanButton()

# DIAGNOSTIC: fires for every ban regardless of path -- if one ban action logs
# multiple players, the multi-ban is happening (and via what index).
func on_shop_item_banned(shop_item, player_index) -> void:
	# Ban-scope guard (catch-all). The device-7 remap lets one ban key reach every
	# player's focused item, so a single ban can land on a slot other than the TAB-
	# focused one. Every ban -- whatever triggered it -- funnels through here, so if
	# it hit a NON-focused player (and it isn't a bot auto-banning its own shop),
	# reverse it: restore the token, drop it from the banned list, re-activate the
	# item, and DON'T remove it from the offering.
	if Coop.only_p1_is_human() and not CoopService.auto_banning \
			and player_index != CoopService.current_player_index:
		var pdata = RunData.players_data[player_index]
		pdata.banned_items.erase(shop_item.item_data.my_id_hash)
		pdata.remaining_ban_token += 1
		if shop_item.has_method("activate"):
			shop_item.activate()
		return
	.on_shop_item_banned(shop_item, player_index)

# The shop item under the cursor for slot pi, or null.
func _shop_item_at(pi, mouse):
	var container = _get_shop_items_container(pi)
	if container == null:
		return null
	for item in container._shop_items:
		if item != null and is_instance_valid(item) and item.active \
				and item.is_visible_in_tree() and item.get_global_rect().has_point(mouse):
			return item
	return null

# Move the keyboard selection to whatever the cursor is over as it moves --
# shop item, reroll/go button, or an owned weapon/item -- so the highlight and
# popup follow the mouse like an up/down nav (and lock/ban act on the hovered
# shop item). Focusing the control drives the same focus_entered chain the
# FocusEmulator uses.
func _update_shop_hover(pi) -> void:
	var target = _shop_hover_target(pi, get_global_mouse_position())
	if target == null or target == _shop_hover_item:
		return
	_shop_hover_item = target
	Utils.focus_player_control(target, pi)

# The carousel (shop <-> stats tabs) for slot pi, or null.
func _shop_carousel(pi):
	# _get_coop_player_container is CoopShop-only (not declared on BaseShop), so
	# invoke it dynamically to satisfy the parser.
	if not has_method("_get_coop_player_container"):
		return null
	var c = call("_get_coop_player_container", pi)
	return c.carousel if (c != null and ("carousel" in c)) else null

# The focusable control under the cursor for slot pi (its focus target), or null.
func _shop_hover_target(pi, mouse):
	var car = _shop_carousel(pi)
	if car != null:
		if _shop_hit(car.arrow_left, mouse):
			return car.arrow_left
		if _shop_hit(car.arrow_right, mouse):
			return car.arrow_right
	var items = _get_shop_items_container(pi)
	if items != null:
		for item in items._shop_items:
			if item != null and is_instance_valid(item) and item.active \
					and item.is_visible_in_tree() and item.get_global_rect().has_point(mouse):
				return item._button
	if _shop_hit(_get_reroll_button(pi), mouse):
		return _get_reroll_button(pi)
	if _shop_hit(_get_go_button(pi), mouse):
		return _get_go_button(pi)
	var gear = _get_gear_container(pi)
	if gear != null:
		for src in [gear.weapons_container, gear.items_container]:
			# The elements live under the InventoryContainer's inner Inventory
			# (_elements), not as its direct children.
			if src == null or not ("_elements" in src) or src._elements == null:
				continue
			for e in src._elements.get_children():
				if e is Control and e.is_visible_in_tree() and e.get_global_rect().has_point(mouse):
					return e
	return null

func _shop_hit(btn, mouse) -> bool:
	return btn != null and btn.is_visible_in_tree() and not btn.disabled and btn.get_global_rect().has_point(mouse)

# Mouse hover + click for the owned-gear actions popup (combine / discard / cancel).
func _handle_shop_popup(popup, event) -> void:
	var mouse = get_global_mouse_position()
	var buttons = [popup._combine_button, popup._discard_button, popup._cancel_button]
	if event is InputEventMouseMotion:
		for btn in buttons:
			if _shop_hit(btn, mouse):
				if btn != _shop_hover_item:
					_shop_hover_item = btn
					Utils.focus_player_control(btn, 0)
				break
		return
	if not (event is InputEventMouseButton and event.pressed and event.button_index == BUTTON_LEFT):
		return
	if _shop_hit(popup._combine_button, mouse):
		popup.emit_signal("item_combine_button_pressed", popup._item_data)
		get_tree().set_input_as_handled()
	elif _shop_hit(popup._discard_button, mouse):
		popup.emit_signal("item_discard_button_pressed", popup._item_data)
		get_tree().set_input_as_handled()
	elif _shop_hit(popup._cancel_button, mouse):
		popup.emit_signal("item_cancel_button_pressed", popup._item_data)
		get_tree().set_input_as_handled()

# Should the bot auto-shop for this player slot? Mirrors the combat AI's dispatch
# (player_movement_behavior.gd): the global enable_autobattler toggle makes EVERY
# slot a bot (pure AutoBattler / WaveLab), while CoopService.is_bot_by_index[pi]
# flags an individual co-op slot added with F1. Then each bot slot's per-bot
# autoshop toggle (CoopService.autoshop_by_index[pi], default on) gates its shop +
# level-ups, so the shop layer can be turned off per bot, independently of combat.
func _should_autoshop(pi) -> bool:
	return OnlineCompat.should_autoshop_slot(self, pi)

func _any_autoshop() -> bool:
	for pi in range(RunData.get_player_count()):
		if _should_autoshop(pi):
			return true
	return false

# One shop scene serves all co-op players (per-player containers). Drive each
# bot-controlled slot's shop in turn, then leave human slots to shop manually --
# the wave only starts once every player (bots via _on_GoButton_pressed below,
# humans by hand) has pressed GO.
func _wait_online_shop_ready(pi) -> bool:
	if not OnlineCompat.is_online(self):
		return true
	var client = OnlineCompat.is_client(self)
	for _attempt in range(40):
		if not is_inside_tree():
			return false
		var gbtn = _get_go_button(pi)
		var rbtn = _get_reroll_button(pi)
		var container = _get_shop_items_container(pi)
		var btns_wired = is_instance_valid(gbtn) and not gbtn.is_connected("pressed", self, "_on_GoButton_pressed") \
				and is_instance_valid(rbtn) and not rbtn.is_connected("pressed", self, "_on_RerollButton_pressed")
		var items_ready = not client
		if client and is_instance_valid(container) and ("_shop_items" in container):
			for node in container._shop_items:
				if is_instance_valid(node) and node.active and node.item_data != null \
						and not node.is_connected("buy_button_pressed", container, "on_shop_item_buy_button_pressed"):
					items_ready = true
					break
		if btns_wired and items_ready:
			yield(get_tree().create_timer(0.10), "timeout")
			return is_inside_tree()
		yield(get_tree().create_timer(0.08), "timeout")
	return is_inside_tree()


func _shop_offering_sig(container, pi) -> String:
	var sig = "%d|%s|" % [
		int(RunData.get_player_currency(pi)),
		str(_reroll_price[pi]) if pi < _reroll_price.size() else "-"
	]
	if is_instance_valid(container) and ("_shop_items" in container):
		for node in container._shop_items:
			if not is_instance_valid(node):
				sig += "X;"
			else:
				var iid = str(node.item_data.my_id) if node.item_data != null else "null"
				sig += "%d,%d,%s,%d;" % [1 if node.active else 0, 1 if node.locked else 0, iid, int(node.value)]
	return sig


func _wait_client_shop_sync(container, pi, prev_sig: String, max_wait: float = 1.8) -> void:
	var elapsed = 0.0
	while elapsed < max_wait:
		if not is_inside_tree():
			return
		if _shop_offering_sig(container, pi) != prev_sig:
			break
		yield(get_tree().create_timer(0.06), "timeout")
		elapsed += 0.06
	if is_inside_tree():
		yield(get_tree().create_timer(0.08), "timeout")


func _trigger_shop_buy(container, node, _pi) -> void:
	if not is_instance_valid(node):
		return
	if OnlineCompat.is_client(self):
		node.emit_signal("buy_button_pressed", node)
	else:
		container.on_shop_item_buy_button_pressed(node)


func _trigger_shop_lock(node, desired_locked: bool) -> void:
	if not is_instance_valid(node):
		return
	if OnlineCompat.is_client(self) and ("_lock_button" in node) and is_instance_valid(node._lock_button):
		node._lock_button.emit_signal("toggled", desired_locked)
	else:
		node.change_lock_status(desired_locked)


func _trigger_shop_reroll(pi) -> void:
	if OnlineCompat.is_online(self):
		var rbtn = _get_reroll_button(pi)
		if is_instance_valid(rbtn):
			rbtn.emit_signal("pressed")
			return
	_on_RerollButton_pressed(pi)


func _trigger_shop_go(pi) -> void:
	if pi < _player_pressed_go_button.size() and _player_pressed_go_button[pi]:
		return
	if OnlineCompat.is_online(self):
		var gbtn = _get_go_button(pi)
		if is_instance_valid(gbtn):
			gbtn.emit_signal("pressed")
			return
	_on_GoButton_pressed(pi)


func _trigger_shop_ban(container, node) -> void:
	if not is_instance_valid(node):
		return
	if OnlineCompat.is_client(self):
		node.emit_signal("ban_item_pressed", node)
	else:
		container.on_shop_item_ban_button_pressed(node)


func _trigger_shop_dismantle(container, scrap) -> void:
	if not is_instance_valid(scrap):
		return
	if OnlineCompat.is_client(self):
		scrap.emit_signal("dismantle_button_pressed", scrap)
	else:
		container.on_shop_item_dismantle_button_pressed(scrap)


func _ml_bridge():
	return get_node_or_null("/root/HakimiMLBridge")


func _ml_bridge_active() -> bool:
	var bridge = _ml_bridge()
	return bridge != null and bridge.has_method("is_ml_active") and bool(bridge.is_ml_active())


func _ml_wait(sec: float) -> float:
	var bridge = _ml_bridge()
	if bridge != null and bridge.has_method("is_headless_render") and bool(bridge.is_headless_render()):
		return max(0.06, sec * 0.25)
	if bridge != null and bridge.has_method("is_speedup_active") and bool(bridge.is_speedup_active()):
		var ts = max(float(Engine.time_scale), 1.0)
		var scaled = sec * 0.5
		var min_wait = 0.04 * ts
		return max(scaled, min_wait)
	return sec


func _auto_shop() -> void:
	if _auto_shop_running:
		return
	_auto_shop_running = true
	yield(get_tree().create_timer(_ml_wait(SETUP_WAIT)), "timeout")
	if not is_inside_tree():
		_auto_shop_running = false
		return
	for pi in range(RunData.get_player_count()):
		if not is_inside_tree():
			_auto_shop_running = false
			return
		if _should_autoshop(pi):
			var online_ok = _wait_online_shop_ready(pi)
			if online_ok is GDScriptFunctionState:
				online_ok = yield(online_ok, "completed")
			if not is_inside_tree() or not online_ok:
				_auto_shop_running = false
				return
			if _should_autoshop(pi):
				yield(_auto_shop_player(pi), "completed")
	_auto_shop_running = false

# Auto-shop a single player: score the offering, buy / reroll / lock-and-save, GO.
# Items carrying hp_start_wave / hp_start_next_wave effects make the buyer start a wave at
# 1 HP (vanilla main.gd players_spawned). A bot cannot play around that (two-machine run 27:
# the host Pacifist bot bought Weird Ghost, started wave 6 at 1/24 and died).
static func _has_wave_start_hp_penalty(item_data) -> bool:
	if item_data == null or not ("effects" in item_data):
		return false
	for effect in item_data.effects:
		if effect != null and ("key" in effect) and (effect.key == "hp_start_wave" or effect.key == "hp_start_next_wave"):
			return true
	return false


func _auto_shop_player(pi) -> void:
	var character = RunData.get_player_character(pi)
	var plan = ShopAdvisor.get_plan(character.my_id if character != null else "")
	# Demon (hp_shop) pays with MAX HP, not materials: get_player_currency is what the
	# buy/reroll buttons check and deduct. Shopping against gold here let the bot spend
	# its Demon down to max_hp=1 (seen dying at wave start on a two-machine bot run).
	var hp_shop = RunData.get_player_effect_bool(Keys.hp_shop_hash, pi)
	var gold_in = RunData.get_player_currency(pi)
	var rerolls = 0
	var buys = 0
	var bought = []
	# Permanent per-character hold: Saver gains +1% damage per 25 materials KEPT,
	# a SOFT bonus that must not starve the build (the guide funds survival first
	# and keeps the rest). So the hold ramps in: nothing before wave 5, then a
	# modest slice of the bank rising with the waves, capped by the plan's floor.
	# Default 0 = the usual spend-everything economy.
	var gold_floor = 0
	if int(plan.get("gold_floor", 0)) > 0:
		var ramp = clamp((RunData.current_wave - 4) * 0.05, 0.0, 0.35)
		gold_floor = int(min(float(plan["gold_floor"]), ramp * gold_in))
	if hp_shop:
		# Keep at least DEMON_HP_FLOOR max HP, and never spend more than half of what we
		# walked in with in one shop.
		gold_floor = int(max(gold_floor, max(DEMON_HP_FLOOR, gold_in / 2)))
	if _materials_are_health(pi):
		# Droid: every material spent is a hit point gone, and the next wave starts with
		# whatever is left. Hold a bar that grows with the waves, and at least a share of
		# what we walked in with.
		var droid_floor = max(DROID_HP_FLOOR_BASE + DROID_HP_FLOOR_PER_WAVE * RunData.current_wave, int(gold_in * DROID_HP_KEEP_RATIO))
		gold_floor = int(max(gold_floor, droid_floor))
	var save_floor = gold_floor   # gold reserved: floor + any locked weapon's price
	var saved_note = ""
	var tried = {}   # ShopItem instance_id -> true, so a failed buy is not retried
	var dismantles = 0
	# Proactive bans: spend the run's ban tokens to permanently remove items this
	# character never wants (e.g. medical guns on a glass cannon) -- they leave BOTH
	# this shop and all future ones (added to banned_items). Done once up front so the
	# buy loop and every later reroll are already clean.
	var ban_state = _apply_bans(pi, plan)
	if ban_state is GDScriptFunctionState:
		yield(ban_state, "completed")
	if not is_inside_tree():
		return
	# Decision provider (chat votes etc.): rounds of "buy X / reroll / done" put to it, with
	# the advisor's scores riding along as the fallback. Replaces the advisor loop below.
	var opts_node = get_node_or_null("/root/HakimiAutobattlerOptions")
	if opts_node != null and opts_node.has_method("get_provider") and opts_node.get_provider() != null:
		yield(_vote_shop_player(pi, plan, gold_floor), "completed")
		return
	var actions = 0
	var on_client = OnlineCompat.is_client(self)
	while actions < MAX_ACTIONS:
		if not is_inside_tree():
			return
		actions += 1
		var gold = RunData.get_player_currency(pi)
		var container = _get_shop_items_container(pi)
		var nodes = container._shop_items
		var best_node = null
		var best_score = plan["min_buy"]
		for node in nodes:
			if node == null or not node.active:
				continue
			if tried.has(node.get_instance_id()):
				continue
			if node.value > gold:
				continue
			if _has_wave_start_hp_penalty(node.item_data):
				continue
			if not node.locked and gold - int(node.value) < save_floor:
				continue
			var sc = ShopAdvisor.score_shop_entry([node.item_data, node.wave_value], plan, pi)
			if node.locked:
				sc += 1000.0
			if sc > best_score:
				best_score = sc
				best_node = node
		if best_node != null:
			tried[best_node.get_instance_id()] = true
			if best_node.locked:
				_trigger_shop_lock(best_node, false)
				save_floor = gold_floor
				if on_client:
					yield(get_tree().create_timer(0.08), "timeout")
					if not is_inside_tree():
						return
			bought.push_back("%s@%d(%.0f)" % [best_node.item_data.my_id, int(best_node.value), best_score])
			buys += 1
			_choose_meca_effect(best_node, plan, pi)
			_trigger_shop_buy(container, best_node, pi)
			yield(get_tree().create_timer(0.22 if on_client else _ml_wait(BUY_WAIT)), "timeout")
			if not is_inside_tree():
				return
			continue
		if dismantles < MAX_DISMANTLES and not hp_shop:
			var scrap = _weapon_to_dismantle(nodes, gold, int(max(save_floor, plan["reroll_keep"])), plan, pi)
			if scrap != null:
				dismantles += 1
				print("BOTLOG DISMANTLE player=%d wave=%d weapon=%s price=%d" % [
					pi, RunData.current_wave, str(scrap.item_data.my_id), int(scrap.get_dismantle_price())])
				var pre_d_sig = _shop_offering_sig(container, pi)
				_trigger_shop_dismantle(container, scrap)
				if on_client:
					yield(_wait_client_shop_sync(container, pi, pre_d_sig, 1.8), "completed")
				else:
					yield(get_tree().create_timer(_ml_wait(BUY_WAIT)), "timeout")
				if not is_inside_tree():
					return
				continue
		if save_floor == gold_floor:
			var target = _weapon_to_save_for(nodes, gold, plan, pi)
			if target != null:
				if not target.locked:
					_trigger_shop_lock(target, true)
				save_floor = gold_floor + int(target.value)
				saved_note = " lock=%s@%d" % [target.item_data.my_id, int(target.value)]
				continue
		var price = _reroll_price[pi]
		var free = price <= 0 or _free_rerolls[pi] > 0 or _has_bonus_free_reroll[pi]
		var keep = plan["reroll_keep"]
		if save_floor > keep:
			keep = save_floor
		var can_pay = gold - price >= keep and rerolls < plan["max_rerolls"]
		var surplus_spend = plan.get("spend_surplus", false) \
			and gold - price >= SURPLUS_KEEP and rerolls < SURPLUS_MAX_REROLLS
		var hunting = not plan.get("prefer_weapons", []).empty() \
			and RunData.get_player_weapons(pi).size() < int(plan.get("max_weapons", 6)) \
			and not _offering_has_preferred(nodes, plan) \
			and gold - price >= HUNT_KEEP and rerolls < HUNT_MAX_REROLLS
		if _reroll_price.size() > pi and (free or can_pay or surplus_spend or hunting):
			rerolls += 1
			tried.clear()
			var pre_r_sig = _shop_offering_sig(container, pi)
			_trigger_shop_reroll(pi)
			if on_client:
				yield(_wait_client_shop_sync(container, pi, pre_r_sig, 1.8), "completed")
			else:
				yield(get_tree().create_timer(_ml_wait(REROLL_WAIT)), "timeout")
			if not is_inside_tree():
				return
			continue
		break
	var _upgraded = _spend_meca_parts(pi, plan)
	print("BOTLOG SHOP player=%d wave=%d gold_in=%d gold_out=%d buys=%d rerolls=%d bought=%s%s" % [
		pi, RunData.current_wave, gold_in, RunData.get_player_currency(pi), buys, rerolls, str(bought), saved_note])
	yield(get_tree().create_timer(_ml_wait(GO_WAIT)), "timeout")
	if is_inside_tree() and _should_autoshop(pi):
		_trigger_shop_go(pi)

# The weapon on offer worth saving for: a strong weapon (tier 2+ / combine) we
# cannot afford this wave but could next wave. Already-locked weapons always
# qualify (we committed to them last wave and must keep reserving), and are
# exempt from the reach cap. Returns the ShopItem node, or null.
# Is any offered weapon one of the plan's prefer_weapons (matched by my_id
# substring)? Used by reroll-to-find to stop rerolling once a taser is on the
# board (the buy loop / lock-and-save then handles acquiring it).
func _offering_has_preferred(nodes, plan) -> bool:
	var prefs = plan.get("prefer_weapons", [])
	if prefs.empty():
		return false
	for node in nodes:
		if node == null or not node.active or not (node.item_data is WeaponData):
			continue
		for pref in prefs:
			if pref in node.item_data.my_id:
				return true
	return false

func _weapon_to_save_for(nodes, gold, plan, pi):
	var best = null
	var best_sc = LOCK_MIN_SCORE
	for node in nodes:
		if node == null or not node.active:
			continue
		if not (node.item_data is WeaponData):
			continue
		if node.value <= gold:
			continue   # affordable now -> the buy loop handles it
		if not node.locked and node.value > gold + LOCK_REACH:
			continue   # a NEW lock must be reachable next wave; a kept one is not dropped
		if not node.locked and not _on_plan_weapon(node.item_data, plan, pi):
			continue   # only save for on-plan weapons -- never hold gold for an off-plan combine
		var sc = ShopAdvisor.score_weapon(node.item_data, plan, pi)
		if node.locked:
			sc += 1000.0
		if sc > best_sc:
			best_sc = sc
			best = node
	return best

# Proactive item bans. If the run has ban mode active (settings ban_mode_toggled ->
# players_data.uses_ban) and tokens remain, ban every offered shop item whose my_id is
# in the plan's ban_items list. ban_item() adds it to banned_items, so ItemService also
# filters it out of every future shop and reroll this run -- a hard, permanent version
# of avoid_weapons that never fires unless the player opted into ban mode. Fixes e.g.
# the medical-gun overrank diluting glass-cannon boards, without a scoring hack.
func _apply_bans(pi, plan):
	var bans = plan.get("ban_items", [])
	if bans.empty() or not RunData.is_ban_active_in_current_run():
		return
	var container = _get_shop_items_container(pi)
	if not is_instance_valid(container):
		return
	var pdata = RunData.players_data[pi]
	var on_client = OnlineCompat.is_client(self)
	CoopService.auto_banning = true
	for node in Array(container._shop_items):
		if not is_inside_tree():
			CoopService.auto_banning = false
			return
		if node == null or not node.active:
			continue
		if pdata.remaining_ban_token <= 0:
			break
		if bans.has(node.item_data.my_id) and not pdata.banned_items.has(node.item_data.my_id_hash):
			var pre_b_sig = _shop_offering_sig(container, pi)
			_trigger_shop_ban(container, node)
			print("BOTLOG BAN player=%d wave=%d item=%s tokens_left=%d" % [
				pi, RunData.current_wave, node.item_data.my_id, pdata.remaining_ban_token])
			if on_client:
				yield(_wait_client_shop_sync(container, pi, pre_b_sig, 1.5), "completed")
	CoopService.auto_banning = false

# Does the weapon match this plan's weapon class (set, or melee/ranged type)?
func _on_plan_weapon(wdata, plan, pi):
	var want_set = plan.get("weapon_set", "")
	if want_set != "":
		return ShopAdvisor.weapon_in_set(wdata, want_set)
	var wt = plan.get("weapon_type", "any")
	return wt == "any" or ShopAdvisor.weapon_type_str(wdata) == wt


# --- Decision-provider shop -----------------------------------------------------------------
# One round = the affordable offering (each item an option, scored by the advisor) plus
# "reroll" (scored at plan.min_buy, so it wins only when nothing is worth buying and it can
# be paid) and "done" (min_buy - 1). The provider picks; -1 falls back to the best score.
func _shop_option(oid, node, plan, pi, can_buy: bool = true) -> Dictionary:
	var idata = node.item_data
	var sc = ShopAdvisor.score_shop_entry([idata, node.wave_value], plan, pi)
	var tier = int(idata.tier) if ("tier" in idata) else 0
	var is_weapon = idata is WeaponData
	var kind = "weapon" if is_weapon else "item"
	var weapon_id = ""
	if is_weapon:
		if "weapon_id" in idata:
			weapon_id = str(idata.weapon_id)
		else:
			weapon_id = str(idata.my_id)
	var wtype = ""
	if is_weapon:
		wtype = ShopAdvisor.weapon_type_str(idata)
	var sets: Array = []
	if is_weapon and ("sets" in idata) and idata.sets != null:
		for s in idata.sets:
			if s == null:
				continue
			if "my_id" in s:
				sets.push_back(str(s.my_id))
			else:
				sets.push_back(str(s))
	var scaling: Array = []
	if is_weapon and ("stats" in idata) and idata.stats != null \
			and ("scaling_stats" in idata.stats) and idata.stats.scaling_stats != null:
		for pair in idata.stats.scaling_stats:
			if pair == null or not (pair is Array) or pair.size() < 2:
				continue
			scaling.push_back([MLStateSerializer.stat_key_name(pair[0]), float(pair[1])])
	var effects: Array = []
	if ("effects" in idata) and idata.effects != null:
		if is_weapon:
			effects = MLStateSerializer.serialize_effects(idata.effects)
		else:
			effects = MLStateSerializer.serialize_effects(ShopAdvisor.effects_after_meca_choice(idata, plan, pi))
	var would_combine = false
	if is_weapon:
		would_combine = ShopAdvisor.would_combine(idata, pi)
	var locked = bool(node.locked)
	var price = int(node.value)
	var meta = {
		"price": price,
		"tier": tier,
		"advisor_score": sc,
		"kind": kind,
		"id": str(idata.my_id),
		"weapon_id": weapon_id,
		"type": wtype,
		"sets": sets,
		"locked": locked,
		"can_buy": can_buy,
		"would_combine": would_combine,
		"effects": effects
	}
	if not scaling.empty():
		meta["scaling"] = scaling
	return {
		"id": oid,
		"label": tr(idata.name),
		"icon": {"game": "brotato", "kind": kind, "id": idata.my_id},
		"meta": meta,
	}


func _vote_shop_player(pi, plan, gold_floor) -> void:
	var opts_node = get_node_or_null("/root/HakimiAutobattlerOptions")
	var ml_active = _ml_bridge_active()
	var gold_in = RunData.get_player_currency(pi)
	var rounds = 0
	var buys = 0
	var rerolls = 0
	var bought = []
	var lock_attempted = {}
	var buy_attempted = {}
	while rounds < VOTE_MAX_ROUNDS:
		rounds += 1
		var gold = RunData.get_player_currency(pi)
		var container = _get_shop_items_container(pi)
		var options = []
		var nodes_by_id = {}
		var held_wep_count = RunData.get_player_weapons(pi).size()
		var max_weps = int(RunData.get_max_weapons(pi)) if RunData.has_method("get_max_weapons") else 6
		var slot = 0
		var active_count = 0
		var locked_count = 0
		var locked_nodes = []
		var all_locked_affordable = true
		for _cnode in container._shop_items:
			if _cnode == null or not _cnode.active or _cnode.item_data == null:
				continue
			active_count += 1
			if bool(_cnode.locked):
				locked_count += 1
				locked_nodes.push_back(_cnode)
				if int(_cnode.value) > gold:
					all_locked_affordable = false
		var unlocked_count = max(0, active_count - locked_count)
		# Keep at least 1 unlocked slot so the bot never traps itself in a 4/4 locked shop deadlock.
		var allow_new_lock = unlocked_count >= 2
		for node in container._shop_items:
			slot += 1
			if node == null or not node.active or node.item_data == null:
				continue
			if _has_wave_start_hp_penalty(node.item_data):
				if bool(node.locked):
					_trigger_shop_lock(node, false)
				continue
			var buy_key = "%d:%s" % [slot, str(node.item_data.my_id)]
			if buy_attempted.has(buy_key):
				continue
			var wep_full_no_combine = (node.item_data is WeaponData) \
					and held_wep_count >= max_weps \
					and not ShopAdvisor.would_combine(node.item_data, pi)
			if wep_full_no_combine:
				if bool(node.locked):
					_trigger_shop_lock(node, false)
				continue
			var price_slot = int(node.value)
			var affordable = price_slot <= gold and (bool(node.locked) or gold - price_slot >= int(gold_floor))
			if not affordable:
				if not ml_active or bool(node.locked) or not allow_new_lock:
					continue
				var lock_oid = "lock%d" % slot
				var lock_key = "%d:%s" % [slot, str(node.item_data.my_id)]
				if lock_attempted.has(lock_key):
					continue
				nodes_by_id[lock_oid] = node
				options.push_back(_shop_option(lock_oid, node, plan, pi, false))
				continue
			var oid = "buy%d" % slot
			nodes_by_id[oid] = node
			options.push_back(_shop_option(oid, node, plan, pi, true))
		var price = int(_reroll_price[pi]) if _reroll_price.size() > pi else 0
		var free = price <= 0 or _free_rerolls[pi] > 0 or _has_bonus_free_reroll[pi]
		var has_rerollable_slot = container._shop_items.empty()
		for _rnode in container._shop_items:
			if _rnode == null or not _rnode.active or _rnode.item_data == null or not bool(_rnode.locked):
				has_rerollable_slot = true
				break
		# Avoid early-wave 1-slot free-reroll hangs (seen with gold_quick_thinking + 3 locked slots in W1-W2).
		var early_free_1slot_hazard = free and RunData.current_wave <= 2 and unlocked_count <= 1
		var can_reroll = has_rerollable_slot \
				and (not early_free_1slot_hazard) \
				and (free or gold - price >= int(plan["reroll_keep"])) \
				and rerolls < int(plan["max_rerolls"]) + VOTE_EXTRA_REROLLS
		if can_reroll:
			options.push_back({"id": "reroll", "label": "刷新 (%d)" % price,
				"meta": {"price": price, "advisor_score": float(plan["min_buy"]),
					"can_reroll": true, "rerolls_used": rerolls}})
		options.push_back({"id": "done", "label": "完成购物",
			"meta": {"advisor_score": float(plan["min_buy"]) - 1.0,
				"can_reroll": can_reroll, "rerolls_used": rerolls, "reroll_price": price}})
		var ctx = {"player": pi, "wave": RunData.current_wave, "gold": gold, "round": rounds,
			"reroll_price": price, "rerolls_used": rerolls, "can_reroll": can_reroll,
			"unlocked_slots": unlocked_count,
			"min_buy": float(plan.get("min_buy", 2.0)),
			"reroll_keep": int(plan.get("reroll_keep", 5)),
			"max_rerolls": int(plan.get("max_rerolls", 15)),
			"gold_floor": int(gold_floor),
			"title": "商店：第 %d 波，%d 材料" % [RunData.current_wave, gold]}
		var choice = opts_node.ask_provider("shop", options, ctx)
		if choice is GDScriptFunctionState:
			choice = yield(choice, "completed")
		if not is_inside_tree():
			return
		if choice < 0 or choice >= options.size():
			choice = opts_node.best_by_advisor(options)
		if choice < 0 or choice >= options.size():
			break
		var oid = options[choice]["id"]
		if oid == "done":
			# Release a jammed all-locked shop when the policy leaves with plenty of gold and declined affordable items.
			if ml_active and active_count > 0 and locked_count >= active_count and all_locked_affordable and gold >= 100:
				for _unode in locked_nodes:
					if is_instance_valid(_unode) and bool(_unode.locked):
						_trigger_shop_lock(_unode, false)
			break
		elif oid == "reroll":
			rerolls += 1
			buy_attempted.clear()
			var pre_vr_sig = _shop_offering_sig(container, pi)
			_trigger_shop_reroll(pi)
			if OnlineCompat.is_client(self):
				yield(_wait_client_shop_sync(container, pi, pre_vr_sig, 1.8), "completed")
			else:
				yield(get_tree().create_timer(_ml_wait(REROLL_WAIT)), "timeout")
		elif str(oid).begins_with("lock"):
			var lnode = nodes_by_id.get(oid, null)
			if lnode != null and is_instance_valid(lnode) and lnode.active:
				if lnode.item_data != null:
					var lslot = str(oid).substr(4)
					lock_attempted["%s:%s" % [lslot, str(lnode.item_data.my_id)]] = true
				if not lnode.locked:
					_trigger_shop_lock(lnode, true)
					if OnlineCompat.is_client(self):
						yield(get_tree().create_timer(0.08), "timeout")
					else:
						yield(get_tree().create_timer(_ml_wait(BUY_WAIT)), "timeout")
		else:
			var node = nodes_by_id.get(oid, null)
			if node != null and is_instance_valid(node) and node.active:
				if node.locked:
					_trigger_shop_lock(node, false)
					if OnlineCompat.is_client(self):
						yield(get_tree().create_timer(0.08), "timeout")
						if not is_inside_tree():
							return
				var bslot = str(oid).substr(3)
				var b_id = str(node.item_data.my_id)
				var b_price = int(node.value)
				var pre_gold = RunData.get_player_currency(pi)
				_choose_meca_effect(node, plan, pi)
				_trigger_shop_buy(container, node, pi)
				yield(get_tree().create_timer(0.22 if OnlineCompat.is_client(self) else _ml_wait(BUY_WAIT)), "timeout")
				if not is_inside_tree():
					return
				var post_gold = RunData.get_player_currency(pi)
				if post_gold == pre_gold and is_instance_valid(node) and node.active \
						and node.item_data != null and str(node.item_data.my_id) == b_id:
					buy_attempted["%s:%s" % [bslot, b_id]] = true
				else:
					bought.push_back("%s@%d" % [b_id, b_price])
					buys += 1
		if not is_inside_tree():
			return
	var _upgraded = _spend_meca_parts(pi, plan)
	print("BOTLOG SHOP player=%d wave=%d gold_in=%d gold_out=%d buys=%d rerolls=%d bought=%s provider=1" % [
		pi, RunData.current_wave, gold_in, RunData.get_player_currency(pi), buys, rerolls, str(bought)])
	yield(get_tree().create_timer(_ml_wait(GO_WAIT)), "timeout")
	if is_inside_tree() and _should_autoshop(pi):
		_trigger_shop_go(pi)


# --- Primal Dread: mecha items, dismantling, meca parts ---------------------------------------

func _materials_are_health(pi) -> bool:
	return RunData.get_player_effect(Keys.generate_hash("materials_as_health"), pi) > 0


# A mecha item on offer carries two stat effects, and the game refuses the purchase until
# one of them is chosen. Choose the one the build plan values more.
func _choose_meca_effect(node, plan, pi) -> void:
	if node == null or node.item_data == null or not ("effect_choice_selected" in node):
		return
	if not node.item_data.is_meca or node.effect_choice_selected >= 0:
		return
	var choice = ShopAdvisor.pick_meca_option(node.item_data, plan, pi)
	if choice < 0:
		return
	if choice == 1:
		node._on_EffectButton1_pressed()
	else:
		node._on_EffectButton0_pressed()
	print("BOTLOG MECA player=%d wave=%d shop=%s effect=%d" % [
		pi, RunData.current_wave, str(node.item_data.my_id), int(node.effect_choice_selected)])


# The cheapest meca upgrade among the weapons held, as [weapon, cost], or [] when no
# held weapon can be mechanized.
func _cheapest_meca_upgrade(dlc, pi) -> Array:
	var best = []
	for w in RunData.get_player_weapons(pi):
		if not ItemService.can_weapon_be_mechanized(w):
			continue
		var cost = int(dlc.get_meca_upgrade_cost(w))
		if best.empty() or cost < best[1] or (cost == best[1] and w.tier > best[0].tier):
			best = [w, cost]
	return best


# The offered mecha weapon to scrap for a meca part, or null. Only one the bot would not
# buy, only on the mecha side (the upgrade it pays for adds evolution), and only when the
# part completes an upgrade right away: each rank costs one part more than the last.
func _weapon_to_dismantle(nodes, gold, keep, plan, pi):
	if not ItemService.has_method("can_weapon_be_mechanized") or not RunData.has_method("get_player_meca_parts"):
		return null
	var dlc = ItemService.get_dlc_data_by_id("primal_dread")
	if dlc == null or RunData.is_mutant_only(pi) or RunData.get_player_effect(Keys.generate_hash("stat_evolution"), pi) < 0:
		return null
	var upgrade = _cheapest_meca_upgrade(dlc, pi)
	if upgrade.empty() or RunData.get_player_meca_parts(pi) + 1 < upgrade[1]:
		return null
	var best = null
	var best_price = 0
	for node in nodes:
		if node == null or not node.active or node.locked or node.item_data == null:
			continue
		if not (node.item_data is WeaponData) or not node.item_data.is_meca:
			continue
		if ShopAdvisor.score_shop_entry([node.item_data, node.wave_value], plan, pi) >= plan["min_buy"]:
			continue   # a weapon the bot wants: buy it or save for it instead
		var price = int(node.get_dismantle_price())
		if gold - price < keep:
			continue
		if best == null or price < best_price:
			best = node
			best_price = price
	return best


# Spend meca parts on the weapons held. Parts cost no materials; the cheapest rank goes
# first because each rank costs one part more than the last and adds less.
func _spend_meca_parts(pi, plan) -> Array:
	var done = []
	if OnlineCompat.is_client(self):
		return done
	if not ItemService.has_method("can_weapon_be_mechanized") or not RunData.has_method("get_player_meca_parts"):
		return done
	var dlc = ItemService.get_dlc_data_by_id("primal_dread")
	if dlc == null or RunData.is_mutant_only(pi):
		return done
	var popup = _get_item_popup(pi)
	while done.size() < MAX_MECA_UPGRADES:
		var parts = RunData.get_player_meca_parts(pi)
		var upgrade = _cheapest_meca_upgrade(dlc, pi)
		if parts <= 0 or upgrade.empty() or upgrade[1] > parts:
			break
		var weapon = upgrade[0]
		var preview = dlc.meca_item(weapon, pi)
		var choice = ShopAdvisor.pick_meca_option(preview, plan, pi)
		if choice < 0:
			break
		var options = ShopAdvisor.meca_options(preview)
		var stat = str(options[choice].key)
		var upgraded = dlc.change_effect_option_to_modular_effect(preview, choice)
		if is_instance_valid(popup) and popup.is_connected("item_meca_upgrade_selected", self, "_on_item_meca_upgrade_selected"):
			popup.emit_signal("item_meca_upgrade_selected", weapon, upgraded)
		else:
			_on_item_meca_upgrade_selected(weapon, upgraded, pi)
		if RunData.get_player_meca_parts(pi) >= parts:
			break   # the game refused it
		done.push_back("%s>rank%d(%s)" % [str(weapon.my_id), int(upgraded.meca_rank), stat])
	if not done.empty():
		print("BOTLOG MECA player=%d wave=%d upgrades=%s parts_left=%d" % [
			pi, RunData.current_wave, str(done), RunData.get_player_meca_parts(pi)])
	return done

extends "res://ui/menus/ingame/upgrades_ui.gd"
# Automatic level-up choices for the AutoBattler bot. When the bot is enabled,
# whenever the level-up UI shows a player their options we pick the upgrade that
# best fits the character's build plan (ShopAdvisor.pick_upgrade), and auto-take
# any consumable/crate item. Gated by AutobattlerOptions.enable_autobattler.

const ShopAdvisor = preload("res://mods-unpacked/Hakimi-AutoCombat/shopping/shop_advisor.gd")
const Coop = preload("res://mods-unpacked/Hakimi-AutoCombat/extensions/ui/menus/run/coop_mouse_select.gd")
const OnlineCompat = preload("res://mods-unpacked/Hakimi-AutoCombat/online_compat.gd")
const MLStateSerializer = preload("res://mods-unpacked/Hakimi-AutoCombat/ml/state_serializer.gd")

const PICK_WAIT = 0.3    # pace between picks -- slow enough to watch each selection land
                         # (also must exceed the container's 0.1s ButtonDelayTimer, or a
                         # rapid 2nd pick hits `if _button_pressed: return` and no-ops)

var _auto_busy = false
var _auto_heartbeat = 0        # bumped each pick; the _process watchdog watches it for stalls
var _auto_seen_heartbeat = 0
var _auto_stall_frames = 0
var _auto_waiting_provider = false   # a decision provider (chat vote) is deciding: watchdog holds off
var _auto_waiting_frames = 0
const PROVIDER_WAIT_CAP_FRAMES = 60 * 90   # 90 s absolute cap on one provider wait
var _plan_cache = {}   # player_index -> plan (co-op players can be different characters)
var _ml_upgrade_rerolls_used = {}   # player_index -> consecutive upgrade rerolls on current level-up
var _focus_outline = null


func _ready() -> void:
	if Coop.only_p1_is_human():
		# Start on the human's own options; TAB cycles to a still-choosing bot.
		CoopService.current_player_index = 0
		_focus_outline = Coop.make_outline()
		add_child(_focus_outline)

# Should THIS player slot's level-up be auto-picked by the bot? Mirrors the shop
# dispatch in base_shop._should_autoshop so combat, shopping and level-ups all
# agree on which slots are bot-controlled: global enable_autobattler makes every
# slot a bot (pure AutoBattler/WaveLab), otherwise it is the per-slot co-op flag
# (F1-added bots). Each bot slot's per-bot autoshop toggle (CoopService.
# autoshop_by_index, default on) then gates shopping AND level-ups for that slot.
# A human slot in a mixed run returns false so the player picks it.
# The level-up / crate-pickup UI runs with CoopService.listening_for_inputs =
# false, so the FocusEmulators swallow the human's mouse clicks on the choose /
# take / discard buttons. Hold it true (when a lone human commands bots) so those
# buttons are mouse-clickable. Harmless mid-wave (those emulators focus nothing).
func _process(_delta: float) -> void:
	if not OnlineCompat.is_online(self):
		Coop.keep_mouse_enabled()
	else:
		if _focus_outline != null:
			_focus_outline.visible = false
	# Outline the TAB-focused player's upgrade panel.
	if _focus_outline != null:
		var fpi = CoopService.current_player_index
		var fc = _get_player_container(fpi) if (fpi >= 0 and fpi < RunData.get_player_count()) else null
		Coop.update_outline_panel(_focus_outline, fc, fpi)
	# Self-healing auto-pick pump. A bot can be left with an unpicked option if the
	# loop ever exits early, or (defensively) if its coroutine dies mid-drain leaving
	# _auto_busy stuck true. Every frame: start the loop when a bot is waiting and
	# none is running; and if a loop is marked busy but has made no progress for
	# ~0.6s while a bot still waits, treat it as dead and reclaim it. Without this a
	# single stall freezes the whole run on the level-up screen.
	if not _bot_is_choosing():
		_auto_stall_frames = 0
		return
	if not _auto_busy:
		_auto_pick_loop()
		return
	if _auto_waiting_provider:
		# A vote window can run 15-30 s; the 40-frame stall reclaim would spawn a second
		# drain loop on top of the waiting one. Hold off (with an absolute cap).
		_auto_waiting_frames += 1
		if _auto_waiting_frames < PROVIDER_WAIT_CAP_FRAMES:
			_auto_stall_frames = 0
			return
		_auto_waiting_provider = false
	if _auto_heartbeat != _auto_seen_heartbeat:
		_auto_seen_heartbeat = _auto_heartbeat
		_auto_stall_frames = 0
	else:
		_auto_stall_frames += 1
		if _auto_stall_frames > 40:
			_auto_busy = false
			_auto_stall_frames = 0


func _bot_is_choosing() -> bool:
	for pi in range(RunData.get_player_count()):
		if pi < _player_is_choosing.size() and _player_is_choosing[pi] and _should_autopick(pi):
			return true
	return false

# The upgrade choose / item take-discard buttons are plain Buttons that do NOT
# receive the GUI click in co-op even with listening_for_inputs held true (the
# same blocker as the shop). So route the mouse to the option under the cursor
# directly: motion moves the selection (highlight follows the mouse), a left-click
# takes it. Only for the lone human (slot 0); bots choose via _auto_pick_loop.
var _upg_hover_ctl = null
func _input(event: InputEvent) -> void:
	if not Coop.only_p1_is_human():
		return
	# TAB cycles the active player. The level-up screen's button focus-navigation
	# consumes TAB before the CoopService global handler sees it, so cycle here too
	# (this node's _input runs before GUI focus handling).
	if event is InputEventKey and event.pressed and not event.echo and event.scancode == KEY_TAB:
		var before = CoopService.current_player_index
		Coop.cycle_focus()
		if CoopService.current_player_index != before:
			get_tree().set_input_as_handled()
		return
	# Drive the TAB-focused player's options (CoopService.current_player_index, set
	# by TAB). Only when that slot is actually choosing right now.
	var pi = CoopService.current_player_index
	if pi < 0 or pi >= _player_is_choosing.size() or not _player_is_choosing[pi]:
		return
	var container = _get_player_container(pi)
	if container == null:
		return
	var mouse = get_global_mouse_position()
	if event is InputEventMouseMotion:
		_update_upg_hover(container, mouse, pi)
		return
	if not (event is InputEventMouseButton and event.pressed and event.button_index == BUTTON_LEFT):
		return
	# Carousel arrows: switch between upgrades, inventory, and character stats.
	var car = container.carousel if ("carousel" in container) else null
	if car != null:
		if _upg_hit(car.arrow_left, mouse):
			car.index = car.index - 1
			get_tree().set_input_as_handled()
			return
		if _upg_hit(car.arrow_right, mouse):
			car.index = car.index + 1
			get_tree().set_input_as_handled()
			return
	# Reroll the upgrade options.
	if ("_reroll_button" in container) and _upg_hit(container._reroll_button, mouse):
		container._on_RerollButton_pressed()
		get_tree().set_input_as_handled()
		return
	if container._upgrades_container.visible:
		for u in [container._upgrade_ui_1, container._upgrade_ui_2, container._upgrade_ui_3, container._upgrade_ui_4]:
			if u != null and is_instance_valid(u) and u.is_visible_in_tree() \
					and u.upgrade_data != null and u.button != null \
					and u.button.get_global_rect().has_point(mouse):
				container._on_choose_button_pressed(u.upgrade_data)
				get_tree().set_input_as_handled()
				return
	elif container._items_container.visible:
		if _upg_hit(container._take_button, mouse):
			container._on_TakeButton_pressed()
			get_tree().set_input_as_handled()
		elif _upg_hit(container._discard_button, mouse):
			container._on_DiscardButton_pressed()
			get_tree().set_input_as_handled()

func _upg_hit(btn, mouse) -> bool:
	return btn != null and btn.is_visible_in_tree() and not btn.disabled and btn.get_global_rect().has_point(mouse)

# Move the keyboard selection to the choose option / item button / tab arrow under
# the cursor.
func _update_upg_hover(container, mouse, pi := 0) -> void:
	var target = null
	var car = container.carousel if ("carousel" in container) else null
	if car != null:
		if _upg_hit(car.arrow_left, mouse):
			target = car.arrow_left
		elif _upg_hit(car.arrow_right, mouse):
			target = car.arrow_right
	if target == null and ("_reroll_button" in container) and _upg_hit(container._reroll_button, mouse):
		target = container._reroll_button
	if target == null and container._upgrades_container.visible:
		for u in [container._upgrade_ui_1, container._upgrade_ui_2, container._upgrade_ui_3, container._upgrade_ui_4]:
			if u != null and is_instance_valid(u) and u.is_visible_in_tree() \
					and u.upgrade_data != null and u.button != null \
					and u.button.get_global_rect().has_point(mouse):
				target = u.button
				break
	elif target == null and container._items_container.visible:
		for btn in [container._take_button, container._discard_button, container._ban_button]:
			if _upg_hit(btn, mouse):
				target = btn
				break
	if target != null and target != _upg_hover_ctl:
		_upg_hover_ctl = target
		# The co-op upgrade container navigates with its OWN focus_emulator (set in
		# _show_next_player_options); focus through it, not the default one.
		var fe = container.focus_emulator if ("focus_emulator" in container) else null
		Utils.focus_player_control(target, pi, fe)

func _should_autopick(pi) -> bool:
	return OnlineCompat.should_autoshop_slot(self, pi)


func _progression_sig(container) -> String:
	if not is_instance_valid(container):
		return "invalid"
	if container._upgrades_container != null and container._upgrades_container.visible:
		var ids = ""
		if ("_old_upgrades" in container) and container._old_upgrades != null:
			for u in container._old_upgrades:
				ids += (str(u.my_id) if u != null else "null") + ","
		return "upg:" + ids
	if container._items_container != null and container._items_container.visible:
		var d = container._item_data if ("_item_data" in container) else null
		var iid = str(d.my_id) if d != null else "null"
		var oid = str(d.get_instance_id()) if d != null else "0"
		return "box:" + iid + ":" + oid
	return "none"


func _wait_client_progression_change(container, pi: int, prev_sig: String, max_wait: float = 1.6) -> void:
	var elapsed = 0.0
	while elapsed < max_wait:
		if not is_inside_tree() or not is_instance_valid(container):
			return
		_auto_heartbeat += 1
		if pi >= _player_is_choosing.size() or not _player_is_choosing[pi]:
			break
		if _progression_sig(container) != prev_sig:
			break
		yield(get_tree().create_timer(0.06), "timeout")
		elapsed += 0.06

func _any_autopick() -> bool:
	for pi in range(RunData.get_player_count()):
		if _should_autopick(pi):
			return true
	return false

func _plan_for(player_index):
	if not _plan_cache.has(player_index):
		var c = RunData.get_player_character(player_index)
		_plan_cache[player_index] = ShopAdvisor.get_plan(c.my_id if c != null else "")
	return _plan_cache[player_index]

func _show_next_player_options() -> bool:
	var r = ._show_next_player_options()
	if r and _any_autopick() and not _auto_busy:
		_auto_pick_loop()
	return r

# Drains the whole level-up queue: pick for every player currently choosing,
# then let each choice surface the next option (which re-enters here, guarded by
# _auto_busy) until nobody is choosing.
func _auto_pick_loop() -> void:
	_auto_busy = true
	_auto_stall_frames = 0
	var guard = 0
	while guard < 60:
		guard += 1
		var acted = false
		for pi in range(RunData.get_player_count()):
			if pi >= _player_is_choosing.size() or not _player_is_choosing[pi]:
				continue
			if not _should_autopick(pi):
				continue   # human slot in a mixed run: let the player choose
			var container = _get_player_container(pi)
			yield(get_tree().create_timer(PICK_WAIT), "timeout")
			if not is_inside_tree() or not is_instance_valid(container):
				_auto_busy = false
				return
			if pi >= _player_is_choosing.size() or not _player_is_choosing[pi]:
				continue   # resolved while we waited
			# A bot IS still waiting on this slot, so mark progress up front: never
			# break out of the drain while any bot has an option, even if a pick is
			# momentarily blocked by the button-delay or the option list is empty.
			acted = true
			_auto_heartbeat += 1
			var on_client = OnlineCompat.is_client(self)
			if container.has_method("is_rainbow_picker_open") and container.is_rainbow_picker_open():
				# Rainbow Crates has its item picker open in place of the crate item:
				# take the random item the crate would have given, then handle it below.
				container._on_rainbow_random_chosen()
				print("BOTLOG RAINBOW player=%d wave=%d pick=random" % [pi, RunData.current_wave])
			elif container._upgrades_container.visible:
				var ups = container._old_upgrades
				if ups != null and ups.size() > 0:
					var plan = _plan_for(pi)
					var idx = ShopAdvisor.pick_upgrade(ups, plan, pi)
					idx = int(clamp(idx, 0, ups.size() - 1))
					# Decision provider (chat votes / ML): offer the four upgrades with
					# rich effects metadata and continuous Pasha stat_score.
					var options = []
					for i in ups.size():
						var u = ups[i]
						var effects_list = []
						var tier_val = 0
						var up_id = ""
						var up_label = ""
						var usc = 0.0
						if u != null:
							if "effects" in u and u.effects != null:
								effects_list = MLStateSerializer.serialize_effects(u.effects)
								usc = float(ShopAdvisor.stat_score(u.effects, plan, pi))
							if "tier" in u:
								tier_val = int(u.tier)
							if "my_id" in u:
								up_id = str(u.my_id)
							up_label = tr(u.name)
						var up_meta = {
							"tier": tier_val,
							"advisor_score": usc,
							"is_advisor_best": (i == idx),
							"effects": effects_list,
							"kind": "upgrade",
							"id": up_id
						}
						options.push_back({"id": up_id, "label": up_label,
							"icon": {"game": "brotato", "kind": "upgrade", "id": up_id},
							"meta": up_meta})
					var can_reroll = false
					var reroll_price = 0
					if ("_reroll_button" in container) and container._reroll_button != null \
							and is_instance_valid(container._reroll_button) \
							and container._reroll_button.is_visible_in_tree() \
							and not container._reroll_button.disabled:
						can_reroll = true
					if "_reroll_price" in container:
						reroll_price = int(container._reroll_price)
					if can_reroll:
						var _up_rr_used = int(_ml_upgrade_rerolls_used.get(pi, 0))
						options.push_back({"id": "reroll", "label": "刷新 (%d)" % reroll_price,
							"icon": {"game": "brotato", "kind": "upgrade", "id": "reroll"},
							"meta": {"price": reroll_price, "can_reroll": true,
								"rerolls_used": _up_rr_used,
								"advisor_score": 0.0, "kind": "reroll"}})
					var choice = _ask_provider("levelup", options, pi)
					if choice is GDScriptFunctionState:
						choice = yield(choice, "completed")
					if not is_inside_tree() or not is_instance_valid(container):
						_auto_busy = false
						return
					var reroll_choice = false
					if choice >= 0 and choice < options.size():
						if str(options[choice].get("id", "")) == "reroll":
							reroll_choice = true
					if reroll_choice:
						if can_reroll and ("_reroll_button" in container) \
								and container._reroll_button != null \
								and is_instance_valid(container._reroll_button) \
								and container._reroll_button.is_visible_in_tree() \
								and not container._reroll_button.disabled:
							_ml_upgrade_rerolls_used[pi] = int(_ml_upgrade_rerolls_used.get(pi, 0)) + 1
							if container.has_method("_on_RerollButton_pressed"):
								container._on_RerollButton_pressed()
							else:
								container._reroll_button.emit_signal("pressed")
							yield(get_tree().create_timer(0.10), "timeout")
						if not is_inside_tree() or not is_instance_valid(container):
							_auto_busy = false
							return
						continue
					_ml_upgrade_rerolls_used[pi] = 0
					if choice >= 0 and choice < ups.size():
						idx = choice
					if pi < _player_is_choosing.size() and _player_is_choosing[pi] and container._upgrades_container.visible:
						if on_client:
							var uis = container._get_upgrade_uis() if container.has_method("_get_upgrade_uis") else [container._upgrade_ui_1, container._upgrade_ui_2, container._upgrade_ui_3, container._upgrade_ui_4]
							if idx < uis.size() and is_instance_valid(uis[idx]) and not uis[idx].is_connected("choose_button_pressed", container, "_on_choose_button_pressed"):
								var prev_u_sig = _progression_sig(container)
								uis[idx].emit_signal("choose_button_pressed", ups[idx])
								yield(_wait_client_progression_change(container, pi, prev_u_sig, 1.6), "completed")
							else:
								yield(get_tree().create_timer(0.10), "timeout")
						else:
							container._on_choose_button_pressed(ups[idx])
			elif container._items_container.visible:
				# A crate/consumable item is shown. Items are free stats -- take
				# them. But an off-plan WEAPON (wrong set/type, e.g. a plank for
				# elemental Mage) does ~0 damage and would waste a weapon slot, so
				# recycle it for gold instead.
				var idata = container._item_data
				var cplan = _plan_for(pi)
				var advisor_take = not (idata is WeaponData and ShopAdvisor.score_weapon(idata, cplan, pi) < 0.0)
				var take = advisor_take
				if idata != null:
					var csc = 0.0
					if idata is WeaponData:
						csc = float(ShopAdvisor.score_weapon(idata, cplan, pi))
					else:
						csc = float(ShopAdvisor.stat_score(ShopAdvisor.effects_after_meca_choice(idata, cplan, pi), cplan, pi))
					var item_meta = _ml_item_meta(container, idata, csc, pi)
					item_meta["advisor_take"] = advisor_take
					var discard_meta = item_meta.duplicate(true)
					discard_meta["advisor_score"] = 0.0 if advisor_take else max(1.0, -csc)
					var options = [
						{"id": "take", "label": "拾取 " + tr(idata.name),
							"icon": {"game": "brotato", "kind": "weapon" if idata is WeaponData else "item", "id": str(idata.my_id)},
							"meta": item_meta},
						{"id": "discard", "label": "回收换取材料",
							"meta": discard_meta},
					]
					var choice = _ask_provider("item", options, pi)
					if choice is GDScriptFunctionState:
						choice = yield(choice, "completed")
					if not is_inside_tree() or not is_instance_valid(container):
						_auto_busy = false
						return
					if choice == 0:
						take = true
					elif choice == 1:
						take = false
				if pi < _player_is_choosing.size() and _player_is_choosing[pi] and container._items_container.visible:
					if take:
						_choose_meca_effect(container, pi)
						# 1.2: Take does nothing at all while its button is disabled -- a
						# weapon with no free slot and no copy of a compatible flavor to
						# combine with. Recycle it instead of waiting on it forever.
						if ("_take_button" in container) and container._take_button.disabled:
							take = false
					if on_client:
						var action_btn = container._take_button if take else container._discard_button
						var orig_method = "_on_TakeButton_pressed" if take else "_on_DiscardButton_pressed"
						if is_instance_valid(action_btn) and not action_btn.is_connected("pressed", container, orig_method):
							var prev_b_sig = _progression_sig(container)
							action_btn.emit_signal("pressed")
							yield(_wait_client_progression_change(container, pi, prev_b_sig, 1.6), "completed")
						else:
							yield(get_tree().create_timer(0.10), "timeout")
					else:
						if take:
							container._on_TakeButton_pressed()
						else:
							container._on_DiscardButton_pressed()
				acted = true
		if not acted:
			break
	_auto_busy = false


# Rich item metadata for ML decide_crate (effects, recycle_gold, weapon fields).
func _ml_item_meta(container, idata, advisor_score: float, pi: int = 0) -> Dictionary:
	var item_meta = {
		"kind": "weapon" if idata is WeaponData else "item",
		"id": str(idata.my_id) if (idata != null and "my_id" in idata) else "",
		"tier": int(idata.tier) if (idata != null and "tier" in idata) else 0,
		"recycle_gold": _ml_recycle_gold(container, idata, pi),
		"advisor_score": advisor_score,
		"effects": []
	}
	if idata != null:
		if "effects" in idata and idata.effects != null:
			item_meta["effects"] = MLStateSerializer.serialize_effects(idata.effects)
		if idata is WeaponData:
			if "weapon_id" in idata:
				item_meta["weapon_id"] = str(idata.weapon_id)
			else:
				item_meta["weapon_id"] = str(idata.my_id)
			item_meta["type"] = ShopAdvisor.weapon_type_str(idata)
			var sets: Array = []
			if ("sets" in idata) and idata.sets != null:
				for s in idata.sets:
					if s == null:
						continue
					if "my_id" in s:
						sets.push_back(str(s.my_id))
					else:
						sets.push_back(str(s))
			item_meta["sets"] = sets
			var scaling: Array = []
			if ("stats" in idata) and idata.stats != null \
					and ("scaling_stats" in idata.stats) and idata.stats.scaling_stats != null:
				for pair in idata.stats.scaling_stats:
					if pair == null or not (pair is Array) or pair.size() < 2:
						continue
					scaling.push_back([MLStateSerializer.stat_key_name(pair[0]), float(pair[1])])
			if not scaling.empty():
				item_meta["scaling"] = scaling
	return item_meta


func _ml_recycle_gold(container, idata, pi: int = 0) -> int:
	if idata != null and ("value" in idata) and ItemService.has_method("get_item_box_recycling_value"):
		var is_wep = (idata is WeaponData)
		return int(ItemService.get_item_box_recycling_value(RunData.current_wave, int(idata.value), pi, is_wep))
	if container != null and is_instance_valid(container):
		if container.has_method("get_recycle_value"):
			return int(container.get_recycle_value())
		if container.has_method("get_discard_gold"):
			return int(container.get_discard_gold())
		if "_recycle_value" in container:
			return int(container._recycle_value)
		if ("_recycle_value_display" in container) and container._recycle_value_display != null \
				and is_instance_valid(container._recycle_value_display):
			var rvd0 = container._recycle_value_display
			if rvd0.has_method("get_value"):
				return int(rvd0.get_value())
			if "value" in rvd0:
				return int(rvd0.value)
			if "_value" in rvd0:
				return int(rvd0._value)
		if ("_discard_button" in container) and container._discard_button != null \
				and is_instance_valid(container._discard_button):
			var rvd = container._discard_button.get_node_or_null("RecycleValueDisplay")
			if rvd != null:
				if rvd.has_method("get_value"):
					return int(rvd.get_value())
				if "value" in rvd:
					return int(rvd.value)
				if "_value" in rvd:
					return int(rvd._value)
	if idata != null and ("value" in idata):
		return int(idata.value)
	return 0


# Primal Dread: a mecha item from a crate comes with two stat effects, and Take does
# nothing until one is chosen. Pick the one the build plan values more.
func _choose_meca_effect(container, pi: int) -> void:
	if not container.has_method("_needs_meca_effect_choice") or container._item_data == null:
		return
	if not container._needs_meca_effect_choice() or container._meca_effect_choice_selected != -1:
		return
	var choice = ShopAdvisor.pick_meca_option(container._item_data, _plan_for(pi), pi)
	if choice == 1:
		container._on_MecaEffectButton1_pressed()
	else:
		container._on_MecaEffectButton0_pressed()
	print("BOTLOG MECA player=%d wave=%d crate=%s effect=%d" % [
		pi, RunData.current_wave, str(container._item_data.my_id), container._meca_effect_choice_selected])


# Ask the registered decision provider (if any) and keep the stall watchdog quiet meanwhile.
# Returns an option index or -1; may yield (callers use the GDScriptFunctionState pattern).
func _ask_provider(kind: String, options: Array, pi: int) -> int:
	var opts = get_node_or_null("/root/HakimiAutobattlerOptions")
	if opts == null or not opts.has_method("get_provider") or opts.get_provider() == null:
		return -1
	_auto_waiting_provider = true
	_auto_waiting_frames = 0
	var ctx = {"player": pi, "wave": RunData.current_wave,
		"title": ("Level %d upgrade" % RunData.get_player_level(pi)) if kind == "levelup" else "Item found"}
	var r = opts.ask_provider(kind, options, ctx)
	if r is GDScriptFunctionState:
		r = yield(r, "completed")
	_auto_waiting_provider = false
	_auto_heartbeat += 1
	return int(r)

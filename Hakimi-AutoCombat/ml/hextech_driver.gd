extends Node

const HARD_BAN_IDS = {
	"prismatic_facebreaker": true,
	"prismatic_infinite_loop": true,
	"gold_quick_thinking": true,
	"prismatic_skilled_sniper": true,
	"gold_five_bone_harvest": true,
}

# Sticky Fingers grants the OTHER 2 augments on the table, so picking it while
# any hard-banned augment is offered would smuggle the banned augment in.
const STICKY_FINGERS_ID = "gold_quick_hands"


func _effective_hard_ban_ids(offers: Array) -> Dictionary:
	var banned = HARD_BAN_IDS.duplicate()
	for o in offers:
		if HARD_BAN_IDS.has(str(o.get("id", ""))):
			banned[STICKY_FINGERS_ID] = true
			break
	return banned
# Hakimi-ML Hextech driver.
# Polls on a wall-clock cadence (0.15s), asks the Python policy for
# HextechSelection picks/rerolls, and resolves secondary HextechChoiceWindow
# modals so unattended runs never stall.

const OnlineCompat = preload("res://mods-unpacked/Hakimi-AutoCombat/online_compat.gd")
const StateSerializer = preload("res://mods-unpacked/Hakimi-AutoCombat/ml/state_serializer.gd")

const POLL_INTERVAL_MS = 60
const FAST_POLL_INTERVAL_MS = 20
const ACTION_PAUSE_MS = 100
const FAST_ACTION_PAUSE_MS = 25

var _last_poll_ms: int = 0
var _last_deep_scan_ms: int = 0
var _pause_until_ms: int = 0
var _last_selection_seen_ms: int = 0


func _ready() -> void:
	pause_mode = Node.PAUSE_MODE_PROCESS


func _is_headless_render(bridge = null) -> bool:
	var b = bridge if bridge != null else get_node_or_null("/root/HakimiMLBridge")
	return b != null and _truthy_call(b, "is_headless_render")


func _pause_after_action(now: int, bridge = null) -> void:
	_pause_until_ms = now + (FAST_ACTION_PAUSE_MS if _is_headless_render(bridge) else ACTION_PAUSE_MS)


func _process(_delta: float) -> void:
	var now = OS.get_ticks_msec()
	if now < _pause_until_ms:
		return
	var bridge = get_node_or_null("/root/HakimiMLBridge")
	var in_wave = bridge != null and bridge.has_method("is_in_wave") and _truthy_call(bridge, "is_in_wave")
	var poll_ms = (250 if in_wave else FAST_POLL_INTERVAL_MS) if _is_headless_render(bridge) else POLL_INTERVAL_MS
	if now - _last_poll_ms < poll_ms:
		return
	_last_poll_ms = now
	if OnlineCompat.is_online(self):
		return
	if not _is_active():
		return
	var deep_interval = 1000 if in_wave else 250
	var do_deep_scan = (now - _last_deep_scan_ms >= deep_interval)
	if do_deep_scan:
		_last_deep_scan_ms = now
	var selections = _find_selection_nodes(do_deep_scan)
	if not selections.empty():
		_last_selection_seen_ms = now
		for node in selections:
			if not is_instance_valid(node):
				continue
			if _handle_selection(node, bridge, now):
				return
	if not do_deep_scan and (now - _last_selection_seen_ms >= 8000):
		return
	var ring_panels = _find_ring_panels()
	for rp in ring_panels:
		if is_instance_valid(rp):
			_handle_ring_panel(rp, now)
			return
	var choices = _find_choice_windows()
	for w in choices:
		if is_instance_valid(w):
			_handle_choice_window(w, now)
			return


func _is_active() -> bool:
	var bridge = get_node_or_null("/root/HakimiMLBridge")
	if bridge != null and bridge.has_method("is_enabled") and _truthy_call(bridge, "is_enabled"):
		return true
	if OnlineCompat.is_online(self):
		return false
	var opts = get_node_or_null("/root/HakimiAutobattlerOptions")
	if opts == null:
		return false
	var autobattler = bool(opts.enable_autobattler) if ("enable_autobattler" in opts) else false
	var autoshop = bool(opts.enable_autoshop) if ("enable_autoshop" in opts) else false
	return autobattler and autoshop


func _truthy_call(obj, method_name: String) -> bool:
	if obj == null or not obj.has_method(method_name):
		return false
	var v = obj.call(method_name)
	return bool(v)


func _is_selection_node(node) -> bool:
	if node == null or not is_instance_valid(node):
		return false
	if not ("_is_closing" in node):
		return false
	if not ("cards" in node):
		return false
	if not ("rerolls_left" in node):
		return false
	return true


func _add_selection_node(node, out: Array, seen: Dictionary) -> void:
	if not _is_selection_node(node):
		return
	var id = node.get_instance_id()
	if seen.has(id):
		return
	seen[id] = true
	out.push_back(node)


func _scan_selections(node, out: Array, seen: Dictionary) -> void:
	if node == null:
		return
	_add_selection_node(node, out, seen)
	var children = node.get_children()
	for c in children:
		_scan_selections(c, out, seen)


func _find_selection_nodes(do_deep_scan: bool = true) -> Array:
	var out: Array = []
	var seen: Dictionary = {}
	var tree = get_tree()
	if tree == null:
		return out
	for n in tree.get_nodes_in_group("hextech_selections"):
		_add_selection_node(n, out, seen)
	if not out.empty() or not do_deep_scan:
		return out
	if tree.root != null:
		_scan_selections(tree.root, out, seen)
	if out.empty() and tree.current_scene != null:
		_scan_selections(tree.current_scene, out, seen)
	return out


func _is_choice_window(node) -> bool:
	if node == null or not is_instance_valid(node):
		return false
	if node.is_queued_for_deletion():
		return false
	var nm = str(node.name)
	if nm.begins_with("HextechChoiceWindow"):
		return true
	if not node.has_signal("picked"):
		return false
	if not node.has_method("pick"):
		return false
	if not ("cards" in node) or not ("options" in node):
		return false
	if not ("chosen" in node):
		return false
	var scr = node.get_script()
	if scr != null and ("resource_path" in scr):
		var path = str(scr.resource_path).to_lower()
		if path.find("hextech_choice_window") >= 0:
			return true
	return true


func _scan_choice_windows(node, out: Array, seen: Dictionary) -> void:
	if node == null:
		return
	if _is_choice_window(node):
		var id = node.get_instance_id()
		if not seen.has(id):
			seen[id] = true
			out.push_back(node)
	var children = node.get_children()
	for c in children:
		_scan_choice_windows(c, out, seen)


func _find_choice_windows() -> Array:
	var out: Array = []
	var seen: Dictionary = {}
	var tree = get_tree()
	if tree == null or tree.root == null:
		return out
	var root = tree.root
	var direct = root.find_node("HextechChoiceWindow", true, false)
	if direct != null:
		_scan_choice_windows(direct, out, seen)
	var wildcard = root.find_node("HextechChoiceWindow*", true, false)
	if wildcard != null:
		_scan_choice_windows(wildcard, out, seen)
	if out.empty() and tree.current_scene != null:
		var scene = tree.current_scene
		var sdirect = scene.find_node("HextechChoiceWindow", true, false)
		if sdirect != null:
			_scan_choice_windows(sdirect, out, seen)
	if out.empty() and OS.get_ticks_msec() - _last_selection_seen_ms < 8000:
		_scan_choice_windows(root, out, seen)
	return out


static func _tier_name_from_value(v) -> String:
	if typeof(v) == TYPE_INT or typeof(v) == TYPE_REAL:
		var n = int(v)
		if n == 1:
			return "silver"
		if n == 2:
			return "gold"
		if n == 3:
			return "prismatic"
		return "silver"
	var s = str(v).strip_edges().to_lower()
	if s == "silver" or s == "gold" or s == "prismatic":
		return s
	return ""


static func _tier_rank(tier_name: String) -> int:
	if tier_name == "prismatic":
		return 3
	if tier_name == "gold":
		return 2
	if tier_name == "silver":
		return 1
	return 0


func _augment_id(aug) -> String:
	if aug == null:
		return ""
	if "id" in aug:
		return str(aug.id)
	if "augment_id" in aug:
		return str(aug.augment_id)
	return ""


func _augment_tier_name(aug, fallback_id: String) -> String:
	if aug != null and ("tier" in aug):
		var t = _tier_name_from_value(aug.tier)
		if t != "":
			return t
	var lower = fallback_id.to_lower()
	if lower.begins_with("silver_"):
		return "silver"
	if lower.begins_with("gold_"):
		return "gold"
	if lower.begins_with("prismatic_"):
		return "prismatic"
	return "silver"


func _card_blocked(card) -> bool:
	if card != null and ("blocked" in card):
		return bool(card.blocked)
	return false


func _handle_selection(node, bridge, now: int) -> bool:
	if node == null or not is_instance_valid(node):
		return false
	if not _is_selection_node(node):
		return false
	if bool(node._is_closing):
		return false
	if ("_waiting" in node) and bool(node._waiting):
		return false
	if ("_eligibility_pending" in node) and bool(node._eligibility_pending):
		return false
	var cards = node.cards
	if cards == null or not (cards is Array) or cards.size() <= 0:
		return false
	var rerolls_left = int(node.rerolls_left)
	var offers: Array = []
	var cards_by_index: Dictionary = {}
	for i in range(cards.size()):
		var card = cards[i]
		if card == null or not is_instance_valid(card):
			return false
		if not ("augment" in card) or card.augment == null:
			return false
		var aug = card.augment
		var aug_id = _augment_id(aug)
		if aug_id == "":
			return false
		var blocked = _card_blocked(card)
		var can_reroll = (not blocked and rerolls_left > 0) or blocked
		var tier_name = _augment_tier_name(aug, aug_id)
		offers.push_back({
			"index": i,
			"id": aug_id,
			"tier": tier_name,
			"can_reroll": can_reroll,
			"can_pick": not blocked
		})
		cards_by_index[i] = card
	if offers.empty():
		return false

	var pi = int(node.player_index) if ("player_index" in node) else 0
	var tier_label = ""
	if "current_tier" in node:
		tier_label = _tier_name_from_value(node.current_tier)
	if tier_label == "":
		tier_label = str(offers[0].get("tier", "silver"))
	var rebuild_pick = bool(node.rebuild_pick) if ("rebuild_pick" in node) else false
	var last_wave_info = {}
	if bridge != null and bridge.has_method("get_last_wave_info"):
		var lw = bridge.call("get_last_wave_info")
		if typeof(lw) == TYPE_DICTIONARY:
			last_wave_info = lw
	var build_state = StateSerializer.serialize_build_state(pi, last_wave_info)

	var resp = {}
	if bridge != null and bridge.has_method("request_sync"):
		resp = bridge.request_sync({
			"type": "decide_hextech",
			"player_index": pi,
			"build_state": build_state,
			"tier": tier_label,
			"rerolls_left": rerolls_left,
			"rebuild_pick": rebuild_pick,
			"offers": offers
		}, 1500)

	var action = ""
	var target_idx = -1
	if typeof(resp) == TYPE_DICTIONARY and not resp.empty():
		action = str(resp.get("action", ""))
		target_idx = int(resp.get("index", -1))

	if action == "reroll":
		var card = cards_by_index.get(target_idx, null)
		if card != null and is_instance_valid(card):
			var blocked = _card_blocked(card)
			if rerolls_left > 0 or blocked:
				if node.has_method("_on_card_single_reroll"):
					print("BOTLOG ML hextech_action=reroll idx=%d id=%s rerolls=%d" % [
						target_idx, _augment_id(card.augment), rerolls_left])
					node._on_card_single_reroll(card)
					_pause_after_action(now, bridge)
					return true

	var effective_ban = _effective_hard_ban_ids(offers)

	if action != "pick":
		# Offline / timeout / unknown: pick highest-tier non-blocked card.
		var best_card = null
		var best_rank = -999
		for i in range(offers.size()):
			var o = offers[i]
			if not bool(o.get("can_pick", false)):
				continue
			var rank = _tier_rank(str(o.get("tier", "silver")))
			if effective_ban.has(str(o.get("id", ""))):
				rank -= 100
			if rank > best_rank:
				best_rank = rank
				best_card = cards_by_index.get(i, null)
		if best_card != null and is_instance_valid(best_card):
			if effective_ban.has(_augment_id(best_card.augment)) and rerolls_left > 0 and node.has_method("_on_card_single_reroll"):
				# All pickable cards are banned/linked-banned: reroll a direct hard-ban first.
				var rr_card = best_card
				for i2 in range(offers.size()):
					if HARD_BAN_IDS.has(str(offers[i2].get("id", ""))) and bool(offers[i2].get("can_reroll", false)):
						var cand_rr = cards_by_index.get(i2, null)
						if cand_rr != null and is_instance_valid(cand_rr):
							rr_card = cand_rr
							break
				print("BOTLOG ML hextech_action=reroll_fallback_ban id=%s rerolls=%d" % [
					_augment_id(rr_card.augment), rerolls_left])
				node._on_card_single_reroll(rr_card)
				_pause_after_action(now, bridge)
				return true
			if ("augment" in best_card) and best_card.augment != null and node.has_method("_on_card_selected"):
				node._on_card_selected(best_card.augment)
				_pause_after_action(now, bridge)
				return true
		return false

	var pick_card = cards_by_index.get(target_idx, null)
	if pick_card != null and is_instance_valid(pick_card) and effective_ban.has(_augment_id(pick_card.augment)):
		# Defense-in-depth: never pick a hard-banned or Sticky-Fingers-smuggled augment
		# if any safe pickable card or reroll exists.
		var has_safe_alt = false
		for _so in offers:
			if bool(_so.get("can_pick", false)) and not effective_ban.has(str(_so.get("id", ""))):
				has_safe_alt = true
				break
		if (not has_safe_alt) and rerolls_left > 0 and node.has_method("_on_card_single_reroll"):
			var rr_ban_card = pick_card
			for _bi in range(offers.size()):
				if HARD_BAN_IDS.has(str(offers[_bi].get("id", ""))) and bool(offers[_bi].get("can_reroll", false)):
					var _cand_b = cards_by_index.get(_bi, null)
					if _cand_b != null and is_instance_valid(_cand_b):
						rr_ban_card = _cand_b
						break
			print("BOTLOG ML hextech_action=reroll_hard_ban idx=%d id=%s rerolls=%d" % [
				target_idx, _augment_id(rr_ban_card.augment), rerolls_left])
			node._on_card_single_reroll(rr_ban_card)
			_pause_after_action(now, bridge)
			return true
		if has_safe_alt:
			pick_card = null
	if pick_card == null or not is_instance_valid(pick_card) or _card_blocked(pick_card):
		pick_card = null
		var best_rank2 = -999
		for i in range(offers.size()):
			var o2 = offers[i]
			if not bool(o2.get("can_pick", false)):
				continue
			var rank2 = _tier_rank(str(o2.get("tier", "silver")))
			if effective_ban.has(str(o2.get("id", ""))):
				rank2 -= 100
			if rank2 > best_rank2:
				best_rank2 = rank2
				pick_card = cards_by_index.get(i, null)
	if pick_card != null and is_instance_valid(pick_card):
		if ("augment" in pick_card) and pick_card.augment != null and node.has_method("_on_card_selected"):
			print("BOTLOG ML hextech_action=pick idx=%d id=%s rerolls=%d" % [
				target_idx, _augment_id(pick_card.augment), rerolls_left])
			node._on_card_selected(pick_card.augment)
			_pause_after_action(now, bridge)
			return true
	return false


func _choice_option_valid(w, i: int) -> bool:
	if w == null or not is_instance_valid(w):
		return false
	var opts = w.options if ("options" in w) else null
	if opts == null or not (opts is Array) or i < 0 or i >= opts.size():
		return false
	if ("card_dimmed" in w):
		var cd = w.card_dimmed
		if cd is Array and i < cd.size() and bool(cd[i]):
			return false
	if ("card_blocked" in w) and ("card_augments" in w):
		var cb = w.card_blocked
		var ca = w.card_augments
		if cb is Array and ca is Array and i < ca.size() and ca[i] != null:
			var aid = _augment_id(ca[i])
			if aid != "" and cb.has(aid):
				return false
	if w.has_method("_dimmed"):
		if bool(w.call("_dimmed", i)):
			return false
	return true


func _is_ring_panel(node) -> bool:
	if node == null or not is_instance_valid(node):
		return false
	if node.is_queued_for_deletion():
		return false
	if not node.has_signal("chosen"):
		return false
	if not node.has_method("toggle") or not node.has_method("confirm"):
		return false
	if not ("stats" in node) or not ("picked" in node) or not ("done" in node):
		return false
	return true


func _scan_ring_panels(node, out: Array, seen: Dictionary) -> void:
	if node == null:
		return
	if _is_ring_panel(node):
		var id = node.get_instance_id()
		if not seen.has(id):
			seen[id] = true
			out.push_back(node)
	for c in node.get_children():
		_scan_ring_panels(c, out, seen)


func _find_ring_panels() -> Array:
	var out: Array = []
	var seen: Dictionary = {}
	var tree = get_tree()
	if tree == null or tree.root == null:
		return out
	_scan_ring_panels(tree.root, out, seen)
	return out


func _handle_ring_panel(rp, now: int) -> void:
	if rp == null or not is_instance_valid(rp) or bool(rp.done):
		return
	var loop_size = 4
	if ("loop" in rp) and rp.loop != null and ("LOOP_SIZE" in rp.loop):
		loop_size = int(rp.loop.LOOP_SIZE)
	var avail = rp.stats if (rp.stats is Array) else []
	if avail.size() < loop_size:
		return
	var preferred = [
		"stat_max_hp",
		"stat_armor",
		"stat_percent_damage",
		"stat_attack_speed",
		"stat_dodge",
		"stat_speed",
		"stat_luck",
		"stat_harvesting",
	]
	for st in preferred:
		if rp.picked.size() >= loop_size:
			break
		if avail.has(st) and not rp.picked.has(st):
			rp.toggle(st)
	for st in avail:
		if rp.picked.size() >= loop_size:
			break
		if not rp.picked.has(st):
			rp.toggle(st)
	if rp.picked.size() >= loop_size:
		print("BOTLOG ML hextech_ring_panel confirm picked=%s" % str(rp.picked))
		rp.confirm()
		_pause_after_action(now)


func _handle_choice_window(w, now: int) -> void:
	if w == null or not is_instance_valid(w):
		return
	if w.is_queued_for_deletion():
		return
	if ("chosen" in w) and int(w.chosen) >= 0:
		return
	if ("_cancelled" in w) and bool(w._cancelled):
		return
	# elite_window.gd (mark_of_the_weak) overrides pick(i) as a TOGGLE rather than a submit!
	# Calling pick(0) repeatedly loops select/deselect forever at 100% CPU; skip() submits cleanly.
	if ("wanted" in w) and ("taken" in w) and w.has_method("skip"):
		print("BOTLOG ML hextech_elite_window skip")
		w.skip()
		_pause_after_action(now)
		return
	var opts = w.options if ("options" in w) else null
	var n_opts = opts.size() if (opts != null and opts is Array) else 0
	var chosen_idx = -1
	if n_opts > 0 and _choice_option_valid(w, 0):
		chosen_idx = 0
	else:
		for i in range(n_opts):
			if _choice_option_valid(w, i):
				chosen_idx = i
				break
	if chosen_idx >= 0:
		if w.has_method("pick"):
			w.pick(chosen_idx)
			_pause_after_action(now)
		return
	# No valid pick: skip/cancel so the run never stalls.
	if w.has_method("skip") and ("skip_button" in w) and w.skip_button != null:
		w.skip()
		_pause_after_action(now)
		return
	if w.has_method("cancel") and ("cancel_enabled" in w) and bool(w.cancel_enabled):
		w.cancel()
		_pause_after_action(now)
		return
	if w.has_signal("skipped"):
		w.emit_signal("skipped")
		if w.has_method("queue_free"):
			w.queue_free()
		_pause_after_action(now)

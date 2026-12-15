extends Node
# Client-side online combat driver for six666-BrotatoOnline.
# On an online Client, BattleReplicaManager mirrors the arena state and
# OnlineInputManager samples movement vectors directly from Input's
# button_move_*_<device> / analog_move_*_<device> actions rather than calling
# PlayerMovementBehavior.get_movement().
# This node evaluates Hakimi's steering for owned local players and pushes
# synthetic analog_move_*_<device> input actions, immediately yielding whenever
# the player presses any manual movement key or exits combat.

const OnlineCompat = preload("res://mods-unpacked/Hakimi-AutoCombat/online_compat.gd")
const DEADZONE: float = 0.05

var _held_actions: Dictionary = {}


func _exit_tree() -> void:
	release_all()


func release_all() -> void:
	if _held_actions.empty():
		return
	for act_name in _held_actions.keys():
		if InputMap.has_action(act_name):
			Input.action_release(act_name)
	_held_actions.clear()


func _release_device_actions(device: int) -> void:
	var prefix = "analog_move_"
	for dir_name in ["left_", "right_", "up_", "down_"]:
		var act = prefix + dir_name + str(device)
		if _held_actions.has(act):
			if InputMap.has_action(act):
				Input.action_release(act)
			_held_actions.erase(act)


func _set_action(act_name: String, pressed: bool, strength: float, active_set: Dictionary) -> void:
	if not InputMap.has_action(act_name):
		return
	if pressed:
		Input.action_press(act_name, clamp(strength, 0.0, 1.0))
		_held_actions[act_name] = true
		active_set[act_name] = true
	elif _held_actions.has(act_name):
		Input.action_release(act_name)
		_held_actions.erase(act_name)


func _apply_move_to_device(device: int, vec: Vector2, active_set: Dictionary) -> void:
	var prefix = "analog_move_"
	_set_action(prefix + "left_" + str(device), vec.x < -DEADZONE, abs(vec.x), active_set)
	_set_action(prefix + "right_" + str(device), vec.x > DEADZONE, abs(vec.x), active_set)
	_set_action(prefix + "up_" + str(device), vec.y < -DEADZONE, abs(vec.y), active_set)
	_set_action(prefix + "down_" + str(device), vec.y > DEADZONE, abs(vec.y), active_set)


func _manual_move_pressed(device: int) -> bool:
	var l_act = "button_move_left_" + str(device)
	var r_act = "button_move_right_" + str(device)
	var u_act = "button_move_up_" + str(device)
	var d_act = "button_move_down_" + str(device)
	if not (InputMap.has_action(l_act) and InputMap.has_action(r_act) and InputMap.has_action(u_act) and InputMap.has_action(d_act)):
		return false
	var v = Input.get_vector(l_act, r_act, u_act, d_act)
	return v.length_squared() > 0.04


func _find_player(main_node, player_index: int):
	if main_node == null or not ("_players" in main_node):
		return null
	for p in main_node._players:
		if is_instance_valid(p) and ("player_index" in p) and int(p.player_index) == player_index:
			return p
	return null


func _physics_process(_delta: float) -> void:
	if not OnlineCompat.is_client(self):
		release_all()
		return
	var opts = get_node_or_null("/root/HakimiAutobattlerOptions")
	if opts == null or not bool(opts.enable_autobattler):
		release_all()
		return
	var tree = get_tree()
	if tree == null or tree.paused:
		release_all()
		return
	var main_node = get_parent()
	if main_node == null or not is_instance_valid(main_node):
		release_all()
		return
	var wt = main_node._wave_timer if ("_wave_timer" in main_node) else null
	if wt == null or not is_instance_valid(wt) or wt.is_stopped() or wt.time_left < 0.05:
		release_all()
		return

	var active_set: Dictionary = {}
	var local_indices = OnlineCompat.get_local_player_indices(self)
	for raw_pi in local_indices:
		var pi = int(raw_pi)
		var player = _find_player(main_node, pi)
		if player == null or ("dead" in player and player.dead) or ("cleaning_up" in player and player.cleaning_up):
			continue
		var device = CoopService.get_remapped_player_device(pi)
		if device < 0:
			continue
		if _manual_move_pressed(device):
			_release_device_actions(device)
			continue
		var beh = null
		if ("_current_movement_behavior" in player) and is_instance_valid(player._current_movement_behavior):
			beh = player._current_movement_behavior
		elif ("_movement_behavior" in player) and is_instance_valid(player._movement_behavior):
			beh = player._movement_behavior
		if beh == null or not beh.has_method("compute_hakimi_client_move"):
			continue
		var move_dir: Vector2 = beh.compute_hakimi_client_move(player)
		if is_nan(move_dir.x) or is_nan(move_dir.y):
			move_dir = Vector2.ZERO
		if move_dir.length_squared() > 1.0:
			move_dir = move_dir.normalized()
		_apply_move_to_device(device, move_dir, active_set)

	for old_act in _held_actions.keys():
		if not active_set.has(old_act):
			if InputMap.has_action(old_act):
				Input.action_release(old_act)
			_held_actions.erase(old_act)

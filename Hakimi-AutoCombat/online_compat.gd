extends Reference
# Compatibility helper for six666-BrotatoOnline + CoopFix-OnlineMouseUI.
# Safely detects online multiplayer sessions and resolves local slot ownership
# so AI control, auto-shopping, level-up picks, mouse focus, and UI overlays
# never hijack remote friends or break CoopService device routing.


static func _get_tree_safe(node: Node):
	if node != null and is_instance_valid(node) and node.is_inside_tree():
		return node.get_tree()
	var ml = Engine.get_main_loop()
	if ml is SceneTree:
		return ml
	return null


static func _get_root_node(node: Node, abs_path: String):
	var tree = _get_tree_safe(node)
	if tree == null or tree.root == null:
		return null
	var rel = abs_path.trim_prefix("/root/")
	return tree.root.get_node_or_null(rel)


static func get_api(node: Node):
	var tree = _get_tree_safe(node)
	if tree == null:
		return null
	var apis = tree.get_nodes_in_group("brotato_online_api")
	for api in apis:
		if is_instance_valid(api) and api.has_method("is_online"):
			return api
	return null


static func is_online(node: Node) -> bool:
	var api = get_api(node)
	return api != null and bool(api.is_online())


static func is_host(node: Node) -> bool:
	var api = get_api(node)
	return api != null and bool(api.is_online()) and api.has_method("is_host") and bool(api.is_host())


static func is_client(node: Node) -> bool:
	var api = get_api(node)
	return api != null and bool(api.is_online()) and api.has_method("is_client") and bool(api.is_client())


static func owns_player(node: Node, player_index: int) -> bool:
	var api = get_api(node)
	if api == null or not bool(api.is_online()):
		return true
	if api.has_method("owns_player"):
		return bool(api.owns_player(player_index))
	return false


static func get_local_player_indices(node: Node) -> Array:
	var api = get_api(node)
	if api == null or not bool(api.is_online()):
		return [0]
	if api.has_method("get_local_player_indices"):
		var indices = api.get_local_player_indices()
		if typeof(indices) == TYPE_ARRAY:
			return indices
	var out: Array = []
	var count = RunData.get_player_count() if RunData != null else 1
	for pi in range(count):
		if owns_player(node, pi):
			out.push_back(pi)
	return out


static func is_ai_controlled_slot(node: Node, player_index: int) -> bool:
	var opts = _get_root_node(node, "/root/HakimiAutobattlerOptions")
	if is_online(node):
		return owns_player(node, player_index) and opts != null and bool(opts.enable_autobattler)
	var coop = _get_root_node(node, "/root/CoopService")
	var is_bot = coop != null and ("is_bot_by_index" in coop) and player_index >= 0 and player_index < coop.is_bot_by_index.size() and bool(coop.is_bot_by_index[player_index])
	return is_bot or (opts != null and bool(opts.enable_autobattler))


static func should_autoshop_slot(node: Node, player_index: int) -> bool:
	var opts = _get_root_node(node, "/root/HakimiAutobattlerOptions")
	if opts == null:
		return false
	if is_online(node):
		if not owns_player(node, player_index):
			return false
		return bool(opts.enable_autobattler) and bool(opts.enable_autoshop)
	var coop = _get_root_node(node, "/root/CoopService")
	if coop != null and ("is_bot_by_index" in coop) and player_index >= 0 and player_index < coop.is_bot_by_index.size() and bool(coop.is_bot_by_index[player_index]):
		return ("autoshop_by_index" in coop) and player_index < coop.autoshop_by_index.size() and bool(coop.autoshop_by_index[player_index])
	if bool(opts.enable_autobattler):
		return bool(opts.enable_autoshop)
	return false

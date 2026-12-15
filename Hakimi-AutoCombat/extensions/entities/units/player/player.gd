extends "res://entities/units/player/player.gd"

const OnlineCompat = preload("res://mods-unpacked/Hakimi-AutoCombat/online_compat.gd")
const HAKIMI_ICON_PATH = "res://mods-unpacked/Hakimi-AutoCombat/ui/defect.png"

var ai_icon: TextureRect = null


func _hakimi_load_icon_texture() -> Texture:
	var f = File.new()
	if f.open(HAKIMI_ICON_PATH, File.READ) != OK:
		return null
	var buf = f.get_buffer(f.get_len())
	f.close()
	var img = Image.new()
	if img.load_png_from_buffer(buf) != OK:
		return null
	var tex = ImageTexture.new()
	tex.create_from_image(img)
	return tex


func _hakimi_build_ai_icon() -> TextureRect:
	var rect = TextureRect.new()
	rect.name = "HakimiAINode"
	rect.margin_left = -50.0
	rect.margin_top = -60.0
	rect.margin_right = -25.0
	rect.margin_bottom = -35.0
	rect.size_flags_horizontal = Control.SIZE_SHRINK_CENTER
	rect.expand = true
	rect.stretch_mode = TextureRect.STRETCH_KEEP_ASPECT_CENTERED
	rect.mouse_filter = Control.MOUSE_FILTER_IGNORE
	var tex = _hakimi_load_icon_texture()
	if tex != null:
		rect.texture = tex
	return rect


func _ready():
	if ai_icon == null:
		ai_icon = _hakimi_build_ai_icon()
		add_child(ai_icon)

	check_marker_params()
	check_smoother_params()

	var options_node = get_node_or_null("/root/HakimiAutobattlerOptions")
	if options_node != null and not options_node.is_connected("setting_changed", self, "on_setting_changed"):
		options_node.connect("setting_changed", self, "on_setting_changed")


func on_setting_changed(_setting_name: String, _value, _mod_name):
	check_marker_params()
	check_smoother_params()


func check_marker_params():
	if ai_icon == null or not is_instance_valid(ai_icon):
		return
	var options_node = get_node_or_null("/root/HakimiAutobattlerOptions")
	var ai_marker_enabled = options_node != null and bool(options_node.enable_ai_marker)
	var pi = int(player_index) if ("player_index" in self) else 0
	var controlled = OnlineCompat.is_ai_controlled_slot(self, pi)

	if ai_marker_enabled and controlled:
		ai_icon.show()
	else:
		ai_icon.hide()


func check_smoother_params():
	var cam = get_node_or_null("/root/Main/Camera")
	if cam == null:
		return
	var pi = int(player_index) if ("player_index" in self) else 0
	if OnlineCompat.is_online(self) and not OnlineCompat.owns_player(self, pi):
		return
	var options_node = get_node_or_null("/root/HakimiAutobattlerOptions")
	var enable_smoothing = options_node != null and bool(options_node.enable_smoothing)
	var smoothing_speed = float(options_node.smoothing_speed) if options_node != null else 1.0
	var controlled = OnlineCompat.is_ai_controlled_slot(self, pi)

	cam.smoothing_enabled = enable_smoothing and controlled
	cam.smoothing_speed = smoothing_speed

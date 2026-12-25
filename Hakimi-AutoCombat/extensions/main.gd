extends "res://main.gd"

const AICanvas = preload("res://mods-unpacked/Hakimi-AutoCombat/extensions/ai_canvas.gd")
const AITelemetry = preload("res://mods-unpacked/Hakimi-AutoCombat/extensions/ai_telemetry.gd")
const CoopFocusHud = preload("res://mods-unpacked/Hakimi-AutoCombat/extensions/coop_focus_hud.gd")
const RunJournal = preload("res://mods-unpacked/Hakimi-AutoCombat/extensions/run_journal.gd")
const ClientOnlineDriver = preload("res://mods-unpacked/Hakimi-AutoCombat/extensions/client_online_driver.gd")

var canvas_layer
var ai_telemetry
var coop_focus_hud
var run_journal
var client_online_driver


func _ready():
	canvas_layer = AICanvas.new()
	add_child(canvas_layer)
	ai_telemetry = AITelemetry.new()
	add_child(ai_telemetry)
	coop_focus_hud = CoopFocusHud.new()
	add_child(coop_focus_hud)
	run_journal = RunJournal.new()
	add_child(run_journal)
	client_online_driver = ClientOnlineDriver.new()
	add_child(client_online_driver)
	var ml_bridge = get_node_or_null("/root/HakimiMLBridge")
	if ml_bridge != null and ml_bridge.has_method("on_wave_start"):
		ml_bridge.on_wave_start(self)
	if ml_bridge != null and ml_bridge.has_method("is_headless_render") and ml_bridge.is_headless_render():
		if is_instance_valid(canvas_layer):
			canvas_layer.visible = false
			canvas_layer.set_process(false)
		if is_instance_valid(coop_focus_hud):
			coop_focus_hud.visible = false
			coop_focus_hud.set_process(false)
		if is_instance_valid(ai_telemetry):
			ai_telemetry.set_process(false)
		if is_instance_valid(client_online_driver):
			client_online_driver.set_process(false)
			client_online_driver.set_physics_process(false)
		var ftm = get_node_or_null("FloatingTextManager")
		if ftm != null:
			ftm.visible = false
			ftm.set_process(false)
			ftm.set_physics_process(false)


# Wave over (timer ran out or everyone died): base sets the run states first, so the
# journal line knows whether the run was lost or won.
func clean_up_room() -> void:
	if is_instance_valid(client_online_driver):
		client_online_driver.release_all()
	.clean_up_room()
	if is_instance_valid(run_journal):
		run_journal.record_wave(self)


func free():
	if is_instance_valid(client_online_driver):
		client_online_driver.release_all()
	if is_instance_valid(canvas_layer) and canvas_layer.get_parent() == self:
		remove_child(canvas_layer)
	.free()

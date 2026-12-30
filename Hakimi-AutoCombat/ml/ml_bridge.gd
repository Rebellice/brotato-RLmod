extends Node
# Hakimi-ML bridge mounted at /root/HakimiMLBridge.
# - Activates ONLY with --ml-port=<port> or a runtime config JSON with enabled:true.
# - Non-blocking NDJSON TCP client (bounded request_sync timeout; never freezes).
# - Physics-synced time-scale controller + simulated tick clock.
# - Registers itself as HakimiAutobattlerOptions.decision_provider when connected.
# - Drives HextechSelection/HextechChoiceWindow through HextechDriver child.

const StateSerializer = preload("res://mods-unpacked/Hakimi-AutoCombat/ml/state_serializer.gd")
const HextechDriver = preload("res://mods-unpacked/Hakimi-AutoCombat/ml/hextech_driver.gd")
const OnlineCompat = preload("res://mods-unpacked/Hakimi-AutoCombat/online_compat.gd")

const PROTOCOL_VERSION = 1
const MOD_VERSION = "4.0.0"
const DEFAULT_PORT = 18765
const DEFAULT_TIME_SCALE = 1.0
const SOCKET_HOST = "127.0.0.1"
const RECV_LIMIT = 1048576

var enabled: bool = false
var _port: int = DEFAULT_PORT
var _target_speed: float = DEFAULT_TIME_SCALE
var _autoloop: bool = false
var _collect_combat: bool = false
var _target_chars: Array = []
var _target_danger: int = 5
var _mode: String = "collect"
var _worker_id: int = -1
var _hextech_installed: bool = false

var _peer = null
var _connected: bool = false
var _handshaken: bool = false
var _connect_started_ms: int = 0
var _reconnect_at_ms: int = 0
var _backoff_ms: int = 1000
var _recv_buf: PoolByteArray = PoolByteArray()
var _req_id: int = 0

var _sim_ticks_ms: float = 0.0
var _phys_ticks: int = 0
var _vsync_saved: bool = false
var _saved_vsync_enabled: bool = true
var _headless_render: bool = false
var _render_loop_off: bool = false
var _window_shrunk: bool = false
var _vs_render_loop_api: int = -1
var _jitter_saved: bool = false
var _saved_jitter_fix: float = 0.5
var _saving_disabled_by_us: bool = false

var _run_id: String = ""
var _run_active: bool = false
var _run_started_sent: bool = false
var _run_start_wall_ms: int = 0
var _run_start_sim_sec: float = 0.0
var _wave_started: bool = false
var _wall_start_ms: int = 0
var _sim_start_sec: float = 0.0
var _phys_start_ticks: int = 0
var _gold_before_wave: int = 0
var _last_wave_info: Dictionary = {}

var _autoplay_set_by_us: bool = false
var _autoshop_set_by_us: bool = false
var _prev_autoshop: bool = false
var _hextech_driver = null
var _autoloop_scene_id: int = 0
var _autoloop_scene_since_ms: int = 0
var _autoloop_last_action_ms: int = 0
var _autoloop_last_scan_ms: int = 0
var _autoloop_logged_scene_id: int = 0
var _post_run_end_ms: int = 0


func _ready() -> void:
	pause_mode = Node.PAUSE_MODE_PROCESS
	_load_startup_config()
	_hextech_installed = _detect_hextech_installed()
	_hextech_driver = HextechDriver.new()
	_hextech_driver.set_name("HextechDriver")
	add_child(_hextech_driver)
	print("BOTLOG ML ready enabled=%s port=%d speed=%.2f autoloop=%s hextech=%s" % [
		str(enabled), _port, _target_speed, str(_autoloop), str(_hextech_installed)])
	if not enabled:
		set_process(false)
		set_physics_process(false)
		return
	set_process(true)
	set_physics_process(true)
	_connect_now()


func _exit_tree() -> void:
	if _saving_disabled_by_us:
		var dbg = get_node_or_null("/root/DebugService")
		if dbg != null and ("disable_saving" in dbg):
			dbg.disable_saving = false
		_saving_disabled_by_us = false
	if _render_loop_off and _vs_render_loop_api == 1:
		VisualServer.set_render_loop_enabled(true)
		_render_loop_off = false
	Engine.time_scale = 1.0
	Engine.iterations_per_second = 60
	Engine.target_fps = 0
	if _jitter_saved:
		Engine.physics_jitter_fix = _saved_jitter_fix
		_jitter_saved = false
	if _vsync_saved:
		OS.vsync_enabled = _saved_vsync_enabled
		_vsync_saved = false
	_unregister_provider()
	if _peer != null:
		if _peer.get_status() == StreamPeerTCP.STATUS_CONNECTED or _peer.get_status() == StreamPeerTCP.STATUS_CONNECTING:
			if _peer.has_method("disconnect_from_host"):
				_peer.disconnect_from_host()
		_peer = null
	_connected = false
	_handshaken = false


# ---------------------------------------------------------------------------
# Config parsing
# ---------------------------------------------------------------------------

func _truthy(v) -> bool:
	if typeof(v) == TYPE_BOOL:
		return bool(v)
	if typeof(v) == TYPE_INT or typeof(v) == TYPE_REAL:
		return float(v) != 0.0
	var s = str(v).strip_edges().to_lower()
	return s == "1" or s == "true" or s == "yes" or s == "on"


func _to_float(v, def_val: float) -> float:
	if typeof(v) == TYPE_INT or typeof(v) == TYPE_REAL:
		return float(v)
	var s = str(v).strip_edges()
	if s == "":
		return def_val
	return float(s)


func _to_int(v, def_val: int) -> int:
	if typeof(v) == TYPE_INT or typeof(v) == TYPE_REAL:
		return int(v)
	var s = str(v).strip_edges()
	if s == "":
		return def_val
	return int(float(s))


func _parse_startup_args() -> Dictionary:
	var args: Dictionary = {}
	var raw = OS.get_cmdline_args()
	var i = 0
	while i < raw.size():
		var a = str(raw[i])
		if a.begins_with("--"):
			var body = a.substr(2)
			var eq = body.find("=")
			if eq >= 0:
				args[body.substr(0, eq)] = body.substr(eq + 1)
			elif i + 1 < raw.size() and not str(raw[i + 1]).begins_with("--") \
					and (body == "ml-port" or body == "ml-speed" or body == "ml-autoloop"):
				args[body] = str(raw[i + 1])
				i += 1
			else:
				args[body] = "1"
		i += 1
	var uargs = Utils.get_startup_arguments()
	if typeof(uargs) == TYPE_DICTIONARY:
		for k in uargs.keys():
			var key = str(k)
			if key.begins_with("--"):
				key = key.substr(2)
			if not args.has(key):
				args[key] = uargs[k]
	return args


func _read_json_file(path: String) -> Dictionary:
	var f = File.new()
	if not f.file_exists(path):
		return {}
	if f.open(path, File.READ) != OK:
		return {}
	var txt = f.get_as_text()
	f.close()
	if txt.strip_edges() == "":
		return {}
	var parsed = parse_json(txt)
	if typeof(parsed) == TYPE_DICTIONARY:
		return parsed
	return {}


func _load_runtime_config() -> Dictionary:
	var paths = [
		"user://hakimi_ml.json",
		"res://mods-unpacked/Hakimi-AutoCombat/ml_runtime.json",
		"C:/XboxGames/Brotato/mods-src/Hakimi-ML/runtime_config.json"
	]
	for path in paths:
		var d = _read_json_file(path)
		if not d.empty() and _truthy(d.get("enabled", false)):
			return d
	return {}


func _apply_config_values(cfg: Dictionary) -> void:
	if cfg == null or cfg.empty():
		return
	if cfg.has("port"):
		var p = _to_int(cfg["port"], DEFAULT_PORT)
		if p > 0:
			_port = p
	elif cfg.has("ml_port"):
		var p2 = _to_int(cfg["ml_port"], DEFAULT_PORT)
		if p2 > 0:
			_port = p2
	if cfg.has("time_scale"):
		_target_speed = _to_float(cfg["time_scale"], _target_speed)
	elif cfg.has("speed"):
		_target_speed = _to_float(cfg["speed"], _target_speed)
	elif cfg.has("ml_speed"):
		_target_speed = _to_float(cfg["ml_speed"], _target_speed)
	if cfg.has("autoloop"):
		_autoloop = _truthy(cfg["autoloop"])
	elif cfg.has("ml_autoloop"):
		_autoloop = _truthy(cfg["ml_autoloop"])
	if cfg.has("collect_combat"):
		_collect_combat = _truthy(cfg["collect_combat"])
	if cfg.has("headless_render"):
		_headless_render = _truthy(cfg["headless_render"])
	elif cfg.has("fast_headless"):
		_headless_render = _truthy(cfg["fast_headless"])
	if cfg.has("target_chars") and cfg["target_chars"] is Array:
		_target_chars = cfg["target_chars"]
	if cfg.has("target_danger"):
		_target_danger = _to_int(cfg["target_danger"], _target_danger)
	if cfg.has("mode"):
		_mode = str(cfg["mode"])


func _load_startup_config() -> void:
	var args = _parse_startup_args()
	var cfg = _load_runtime_config()
	var has_port_arg = args.has("ml-port") or args.has("ml_port") or args.has("mlport")
	var cfg_enabled = _truthy(cfg.get("enabled", false))
	if not has_port_arg and not cfg_enabled:
		enabled = false
		return
	enabled = true
	_apply_config_values(cfg)
	if has_port_arg:
		var pv = args.get("ml-port", args.get("ml_port", args.get("mlport", DEFAULT_PORT)))
		var p = _to_int(pv, DEFAULT_PORT)
		if p > 0:
			_port = p
	if args.has("ml-speed") or args.has("ml_speed"):
		var sv = args.get("ml-speed", args.get("ml_speed"))
		_target_speed = clamp(_to_float(sv, _target_speed), 1.0, 20.0)
	if args.has("ml-autoloop") or args.has("ml_autoloop"):
		_autoloop = _truthy(args.get("ml-autoloop", args.get("ml_autoloop")))
	if args.has("ml-headless") or args.has("ml_headless"):
		_headless_render = _truthy(args.get("ml-headless", args.get("ml_headless")))
	if args.has("ml-worker-id") or args.has("ml_worker_id"):
		_worker_id = _to_int(args.get("ml-worker-id", args.get("ml_worker_id")), -1)


func _detect_hextech_installed() -> bool:
	var tree = get_tree()
	if tree != null and tree.root != null:
		if tree.root.get_node_or_null("HextechService") != null:
			return true
	var f = File.new()
	if f.file_exists("res://mods-unpacked/Untargetable-Hextech/mod_main.gd"):
		return true
	return false


# ---------------------------------------------------------------------------
# Speed controller
# ---------------------------------------------------------------------------

func is_enabled() -> bool:
	return enabled


func is_ml_active() -> bool:
	return enabled and _connected and _handshaken


func is_speedup_active() -> bool:
	return enabled and _target_speed > 1.01


func is_headless_render() -> bool:
	return enabled and _headless_render


func is_in_wave() -> bool:
	return _in_wave


func sim_ticks_msec() -> int:
	if is_speedup_active():
		return int(_sim_ticks_ms)
	return OS.get_ticks_msec()


func _physics_process(delta: float) -> void:
	if not enabled:
		return
	var tree = get_tree()
	if tree != null and tree.paused:
		return
	_sim_ticks_ms += delta * 1000.0
	_phys_ticks += 1


func _sim_now_sec() -> float:
	return float(sim_ticks_msec()) / 1000.0


var _in_wave: bool = false

func _apply_render_state() -> void:
	if not enabled or not _headless_render:
		if _render_loop_off and _vs_render_loop_api == 1:
			VisualServer.set_render_loop_enabled(true)
			_render_loop_off = false
		if _saving_disabled_by_us:
			var dbg_off = get_node_or_null("/root/DebugService")
			if dbg_off != null and ("disable_saving" in dbg_off):
				dbg_off.disable_saving = false
			_saving_disabled_by_us = false
		return
	if not _saving_disabled_by_us:
		var dbg_on = get_node_or_null("/root/DebugService")
		if dbg_on != null and ("disable_saving" in dbg_on) and not bool(dbg_on.disable_saving):
			dbg_on.disable_saving = true
			_saving_disabled_by_us = true
	if not _window_shrunk:
		OS.window_size = Vector2(320, 180)
		OS.vsync_enabled = false
		Engine.target_fps = 60
		OS.low_processor_usage_mode = false
		_window_shrunk = true
	if _vs_render_loop_api == -1:
		_vs_render_loop_api = 1 if VisualServer.has_method("set_render_loop_enabled") else 0
		print("BOTLOG ML headless_render vs_render_loop_api=%d" % _vs_render_loop_api)
	if _vs_render_loop_api == 1 and not _render_loop_off:
		VisualServer.set_render_loop_enabled(false)
		_render_loop_off = true


func _apply_speed() -> void:
	if not enabled:
		return
	if _target_speed > 1.0 and _in_wave:
		var ts = clamp(_target_speed, 1.0, 20.0)
		var target_ips = int(clamp(round(60.0 * ts), 60, 1200))
		if not is_equal_approx(Engine.time_scale, ts):
			Engine.time_scale = ts
		if Engine.iterations_per_second != target_ips:
			Engine.iterations_per_second = target_ips
		if not _jitter_saved:
			_saved_jitter_fix = Engine.physics_jitter_fix
			_jitter_saved = true
		if Engine.physics_jitter_fix != 0.0:
			Engine.physics_jitter_fix = 0.0
		Engine.target_fps = 60 if _headless_render else 120
		OS.low_processor_usage_mode = false
		if not _vsync_saved:
			_saved_vsync_enabled = OS.vsync_enabled
			_vsync_saved = true
		if OS.vsync_enabled:
			OS.vsync_enabled = false
	else:
		if not is_equal_approx(Engine.time_scale, 1.0):
			Engine.time_scale = 1.0
		if Engine.iterations_per_second != 60:
			Engine.iterations_per_second = 60
		if _jitter_saved:
			Engine.physics_jitter_fix = _saved_jitter_fix
			_jitter_saved = false
		if _headless_render:
			Engine.target_fps = 60
			if OS.vsync_enabled:
				OS.vsync_enabled = false
		elif _vsync_saved:
			OS.vsync_enabled = _saved_vsync_enabled
			_vsync_saved = false
	_apply_render_state()


# ---------------------------------------------------------------------------
# TCP NDJSON transport
# ---------------------------------------------------------------------------

func _schedule_reconnect() -> void:
	var now = OS.get_ticks_msec()
	_reconnect_at_ms = now + _backoff_ms
	_backoff_ms = int(min(_backoff_ms * 2, 8000))


func _connect_now() -> void:
	if not enabled:
		return
	_peer = StreamPeerTCP.new()
	_connected = false
	_handshaken = false
	var err = _peer.connect_to_host(SOCKET_HOST, _port)
	if err != OK:
		_peer = null
		_schedule_reconnect()
	else:
		_connect_started_ms = OS.get_ticks_msec()


func _drop_peer() -> void:
	_connected = false
	_handshaken = false
	if _peer != null:
		if _peer.get_status() == StreamPeerTCP.STATUS_CONNECTED or _peer.get_status() == StreamPeerTCP.STATUS_CONNECTING:
			if _peer.has_method("disconnect_from_host"):
				_peer.disconnect_from_host()
		_peer = null
	_recv_buf = PoolByteArray()
	_connect_started_ms = 0
	_unregister_provider()
	_schedule_reconnect()


func _poll_read_raw() -> void:
	if _peer == null:
		return
	if _peer.get_status() != StreamPeerTCP.STATUS_CONNECTED:
		return
	var guard = 0
	while guard < 64:
		guard += 1
		var avail = _peer.get_available_bytes()
		if avail <= 0:
			break
		var res = _peer.get_partial_data(avail)
		if typeof(res) != TYPE_ARRAY or res.size() < 2:
			break
		if int(res[0]) != OK:
			break
		var chunk = res[1]
		if chunk == null or chunk.size() <= 0:
			break
		_recv_buf.append_array(chunk)
		if _recv_buf.size() > RECV_LIMIT:
			_recv_buf = PoolByteArray()


func _extract_messages() -> Array:
	var msgs: Array = []
	while true:
		var size = _recv_buf.size()
		if size <= 0:
			break
		var nl = -1
		for i in range(size):
			if int(_recv_buf[i]) == 10:
				nl = i
				break
		if nl < 0:
			break
		var line_bytes = PoolByteArray()
		if nl > 0:
			line_bytes = _recv_buf.subarray(0, nl - 1)
		if nl + 1 < size:
			_recv_buf = _recv_buf.subarray(nl + 1, size - 1)
		else:
			_recv_buf = PoolByteArray()
		if line_bytes.size() <= 0:
			continue
		var line = line_bytes.get_string_from_utf8()
		if line.strip_edges() == "":
			continue
		var parsed = parse_json(line)
		if typeof(parsed) == TYPE_DICTIONARY:
			msgs.push_back(parsed)
	return msgs


func _poll_transport() -> Array:
	if _peer == null:
		return []
	_peer.poll()
	var st = _peer.get_status()
	if st == StreamPeerTCP.STATUS_CONNECTED:
		_poll_read_raw()
		if not _connected:
			_connected = true
			_handshaken = false
			_backoff_ms = 1000
			_connect_started_ms = 0
			_on_connected()
	elif st == StreamPeerTCP.STATUS_CONNECTING:
		if _connect_started_ms > 0 and OS.get_ticks_msec() - _connect_started_ms > 3000:
			_drop_peer()
	else:
		_drop_peer()
	return _extract_messages()


func _process(_delta: float) -> void:
	if not enabled:
		return
	_apply_speed()
	var now = OS.get_ticks_msec()
	if _peer != null:
		var _msgs = _poll_transport()
	else:
		if now >= _reconnect_at_ms:
			_connect_now()
	if _connected and _handshaken:
		_ensure_provider()
		if _run_active and not _run_started_sent:
			_run_started_sent = _send_run_start(null)
	if _autoloop and enabled and not OnlineCompat.is_online(self):
		_autoloop_tick(now)


func _send_async(payload: Dictionary) -> bool:
	if not enabled or not _connected or _peer == null:
		return false
	if _peer.get_status() != StreamPeerTCP.STATUS_CONNECTED:
		return false
	var p = payload.duplicate(true)
	_req_id += 1
	p["req_id"] = _req_id
	if str(p.get("type", "")) != "hello" and not p.has("run_id"):
		p["run_id"] = _get_run_id()
	var line = to_json(p) + "\n"
	var err = _peer.put_data(line.to_utf8())
	if err != OK:
		_drop_peer()
		return false
	return true


func request_sync(payload: Dictionary, timeout_ms: int = 180) -> Dictionary:
	if not enabled or not _connected or _peer == null:
		return {}
	if _peer.get_status() != StreamPeerTCP.STATUS_CONNECTED:
		return {}
	if not payload.has("type"):
		return {}
	var p = payload.duplicate(true)
	_req_id += 1
	var rid = _req_id
	p["req_id"] = rid
	if str(p.get("type", "")) != "hello" and not p.has("run_id"):
		p["run_id"] = _get_run_id()
	var line = to_json(p) + "\n"
	var err = _peer.put_data(line.to_utf8())
	if err != OK:
		_drop_peer()
		return {}
	var deadline = OS.get_ticks_msec() + int(max(1, timeout_ms))
	while true:
		if _peer == null:
			return {}
		_peer.poll()
		if _peer.get_status() != StreamPeerTCP.STATUS_CONNECTED:
			_drop_peer()
			return {}
		_poll_read_raw()
		var msgs = _extract_messages()
		for m in msgs:
			if typeof(m) == TYPE_DICTIONARY:
				if int(m.get("req_id", -1)) == rid:
					return m
		if OS.get_ticks_msec() >= deadline:
			break
		OS.delay_msec(1)
	return {}


func _on_connected() -> void:
	_handshaken = false
	var cfg = request_sync({
		"type": "hello",
		"protocol_version": PROTOCOL_VERSION,
		"mod_version": MOD_VERSION,
		"hextech_installed": _hextech_installed,
		"worker_id": _worker_id
	}, 500)
	if not _connected or _peer == null:
		return
	if typeof(cfg) == TYPE_DICTIONARY and not cfg.empty():
		if str(cfg.get("type", "")) == "config" or cfg.has("time_scale"):
			_apply_server_config(cfg)
	_handshaken = true
	print("BOTLOG ML connected mode=%s time_scale=%.2f autoloop=%s danger=%d" % [
		_mode, _target_speed, str(_autoloop), _target_danger])
	_apply_speed()
	_ensure_provider()


func _apply_server_config(cfg: Dictionary) -> void:
	if cfg == null or cfg.empty():
		return
	if cfg.has("mode"):
		_mode = str(cfg["mode"])
	if cfg.has("time_scale"):
		_target_speed = clamp(_to_float(cfg["time_scale"], _target_speed), 1.0, 20.0)
	if cfg.has("autoloop"):
		_autoloop = _truthy(cfg["autoloop"])
	if cfg.has("collect_combat"):
		_collect_combat = _truthy(cfg["collect_combat"])
	if cfg.has("headless_render"):
		_headless_render = _truthy(cfg["headless_render"])
	if cfg.has("target_chars") and cfg["target_chars"] is Array:
		_target_chars = cfg["target_chars"]
	if cfg.has("target_danger"):
		_target_danger = _to_int(cfg["target_danger"], _target_danger)


# ---------------------------------------------------------------------------
# Decision provider registration
# ---------------------------------------------------------------------------

func _ensure_provider() -> void:
	if not _connected or not _handshaken:
		return
	var opts = get_node_or_null("/root/HakimiAutobattlerOptions")
	if opts == null:
		return
	if "decision_provider" in opts:
		if opts.decision_provider != self:
			opts.decision_provider = self
	if _autoloop and ("enable_autoplay_selection" in opts):
		if not bool(opts.enable_autoplay_selection):
			opts.enable_autoplay_selection = true
			_autoplay_set_by_us = true
	if _autoloop and ("enable_autoshop" in opts):
		if not bool(opts.enable_autoshop):
			_prev_autoshop = bool(opts.enable_autoshop)
			opts.enable_autoshop = true
			_autoshop_set_by_us = true


func _unregister_provider() -> void:
	var opts = get_node_or_null("/root/HakimiAutobattlerOptions")
	if opts == null:
		return
	if ("decision_provider" in opts) and opts.decision_provider == self:
		opts.decision_provider = null
	if _autoplay_set_by_us and ("enable_autoplay_selection" in opts):
		opts.enable_autoplay_selection = false
		_autoplay_set_by_us = false
	if _autoshop_set_by_us and ("enable_autoshop" in opts):
		opts.enable_autoshop = _prev_autoshop
		_autoshop_set_by_us = false


# ---------------------------------------------------------------------------
# Run / wave lifecycle
# ---------------------------------------------------------------------------

func _get_run_id() -> String:
	if RunData != null and RunData.has_meta("botato_run_id"):
		return str(RunData.get_meta("botato_run_id"))
	if _run_id == "":
		_run_id = "%d-%d-%d" % [OS.get_unix_time(), OS.get_process_id(), randi() % 10000]
	return _run_id


func _send_run_start(_main) -> bool:
	var char_id = ""
	var character = RunData.get_player_character(0)
	if character != null and ("my_id" in character):
		char_id = str(character.my_id)
	var starting_weapon = ""
	var ws = RunData.get_player_weapons(0)
	if ws != null and ws.size() > 0 and ws[0] != null:
		if "my_id" in ws[0]:
			starting_weapon = str(ws[0].my_id)
		elif "weapon_id" in ws[0]:
			starting_weapon = str(ws[0].weapon_id)
	return _send_async({
		"type": "run_start",
		"run_id": _run_id,
		"character_id": char_id,
		"danger": int(RunData.current_difficulty),
		"starting_weapon": starting_weapon,
		"hextech_installed": _hextech_installed,
		"time_scale": float(Engine.time_scale)
	})


func on_wave_start(main) -> void:
	if not enabled:
		return
	var run_id = _get_run_id()
	if (not _run_active) or _run_id != run_id:
		_run_id = run_id
		_run_active = true
		_run_started_sent = false
		_run_start_wall_ms = OS.get_ticks_msec()
		_run_start_sim_sec = _sim_now_sec()
	_wall_start_ms = OS.get_ticks_msec()
	_sim_start_sec = _sim_now_sec()
	_phys_start_ticks = _phys_ticks
	_gold_before_wave = int(RunData.get_player_currency(0)) if RunData.get_player_count() > 0 else 0
	_wave_started = true
	_in_wave = true
	_post_run_end_ms = 0
	_apply_speed()
	if not _run_started_sent:
		_run_started_sent = _send_run_start(main)


func get_last_wave_info() -> Dictionary:
	return _last_wave_info.duplicate(true)


func _send_run_end(_main, result: String, wave_num: int) -> void:
	var char_id = ""
	var character = RunData.get_player_character(0)
	if character != null and ("my_id" in character):
		char_id = str(character.my_id)
	var final_state = StateSerializer.serialize_build_state(0, _last_wave_info)
	var now_ms = OS.get_ticks_msec()
	var total_wall = float(now_ms - _run_start_wall_ms) / 1000.0
	if total_wall < 0.0:
		total_wall = 0.0
	var total_sim = _sim_now_sec() - _run_start_sim_sec
	if total_sim < 0.0:
		total_sim = 0.0
	var avg = 1.0
	if total_wall > 0.0001:
		avg = total_sim / total_wall
	_send_async({
		"type": "run_end",
		"run_id": _run_id,
		"won": result == "won",
		"final_wave": wave_num,
		"character_id": char_id,
		"danger": int(RunData.current_difficulty),
		"total_wall_sec": total_wall,
		"total_sim_sec": total_sim,
		"avg_speedup": avg,
		"final_build_state": final_state
	})
	_run_active = false
	_run_started_sent = false
	_post_run_end_ms = now_ms


func on_wave_end(main, wave_stats: Dictionary) -> void:
	if not enabled:
		return
	if typeof(wave_stats) != TYPE_DICTIONARY:
		wave_stats = {}
	var wave_num = int(wave_stats.get("wave", RunData.current_wave))
	var result = str(wave_stats.get("result", "ok"))
	var damage_taken = float(wave_stats.get("damage_taken", 0.0))
	var hits_taken = int(wave_stats.get("hits_taken", 0))
	var death_time = float(wave_stats.get("death_time", -1.0))
	var gold_after = int(wave_stats.get("gold_after", wave_stats.get("gold", RunData.get_player_currency(0))))
	var gold_before = _gold_before_wave if _wave_started else gold_after
	var gold_earned = int(wave_stats.get("gold_earned", gold_after - gold_before))
	var now_ms = OS.get_ticks_msec()
	var wall_sec = 0.0
	if _wave_started:
		wall_sec = float(now_ms - _wall_start_ms) / 1000.0
	if wall_sec < 0.0:
		wall_sec = 0.0
	var sim_sec = 0.0
	if _wave_started:
		sim_sec = _sim_now_sec() - _sim_start_sec
	if sim_sec < 0.0:
		sim_sec = 0.0
	var phys_ticks = 0
	if _wave_started:
		phys_ticks = _phys_ticks - _phys_start_ticks
	if phys_ticks < 0:
		phys_ticks = 0
	var effective_speedup = 1.0
	if wall_sec > 0.0001:
		effective_speedup = sim_sec / wall_sec
	var phys_fps = 0.0
	if sim_sec > 0.0001:
		phys_fps = float(phys_ticks) / sim_sec
	var last_info = {
		"damage_taken": damage_taken,
		"hits_taken": hits_taken,
		"gold_earned": gold_earned
	}
	_last_wave_info = last_info
	var build_state = StateSerializer.serialize_build_state(0, last_info)
	print("BOTLOG ML wave_end wave=%d result=%s dmg=%.1f gold_earned=%d wall=%.2fs sim=%.2fs speedup=%.2fx phys_fps=%.1f" % [
		wave_num, result, damage_taken, gold_earned, wall_sec, sim_sec, effective_speedup, phys_fps])
	_send_async({
		"type": "wave_end",
		"run_id": _run_id,
		"wave": wave_num,
		"result": result,
		"damage_taken": damage_taken,
		"hits_taken": hits_taken,
		"death_time": death_time,
		"gold_before": gold_before,
		"gold_after": gold_after,
		"gold_earned": gold_earned,
		"wall_sec": wall_sec,
		"sim_sec": sim_sec,
		"phys_ticks": phys_ticks,
		"effective_speedup": effective_speedup,
		"phys_fps": phys_fps,
		"build_state": build_state
	})
	_wave_started = false
	_in_wave = false
	_apply_speed()
	if result == "won" or result == "lost" or result == "wave_failed":
		_send_run_end(main, result, wave_num)


# ---------------------------------------------------------------------------
# Decision API (called by HakimiAutobattlerOptions.ask_provider)
# ---------------------------------------------------------------------------

func decide(kind: String, options: Array, ctx: Dictionary = {}) -> int:
	if not enabled or not _connected or not _handshaken:
		return -1
	if options == null or options.empty():
		return -1
	if kind == "character" or kind == "weapon" or kind == "difficulty":
		return _decide_menu(kind, options, ctx)
	if kind == "levelup":
		return _decide_upgrade(options, ctx)
	if kind == "item":
		return _decide_crate(options, ctx)
	if kind == "shop":
		return _decide_shop(options, ctx)
	return -1


func _decide_menu(kind: String, options: Array, ctx: Dictionary) -> int:
	var offers: Array = []
	for i in range(options.size()):
		var o = options[i]
		if typeof(o) != TYPE_DICTIONARY:
			continue
		var entry = {"index": i, "id": str(o.get("id", ""))}
		var meta = o.get("meta", {})
		if typeof(meta) == TYPE_DICTIONARY:
			if meta.has("danger"):
				entry["danger"] = int(meta["danger"])
			if meta.has("advisor_score"):
				entry["advisor_score"] = float(meta["advisor_score"])
			if meta.has("weapon_id"):
				entry["weapon_id"] = str(meta["weapon_id"])
			if meta.has("type"):
				entry["type"] = str(meta["type"])
			if meta.has("sets"):
				entry["sets"] = meta["sets"]
		offers.push_back(entry)
	if offers.empty():
		return -1
	var payload = {
		"type": "decide_menu",
		"kind": kind,
		"options": offers
	}
	if ctx.has("player"):
		payload["player_index"] = int(ctx.get("player", 0))
	if ctx.has("character_id"):
		payload["character_id"] = str(ctx.get("character_id", ""))
	var resp = request_sync(payload, 4000)
	if resp.empty():
		return -1
	if str(resp.get("action", "")) != "pick":
		return -1
	var idx = int(resp.get("index", -1))
	if idx >= 0 and idx < options.size():
		return idx
	return -1


func _decide_shop(options: Array, ctx: Dictionary) -> int:
	var offers: Array = []
	var offer_indices: Dictionary = {}
	var reroll_idx = -1
	var done_idx = -1
	var reroll_price_opt = 0
	var rerolls_used_opt = 0
	for i in range(options.size()):
		var o = options[i]
		if typeof(o) != TYPE_DICTIONARY:
			continue
		var oid = str(o.get("id", ""))
		var meta = o.get("meta", {})
		if typeof(meta) != TYPE_DICTIONARY:
			meta = {}
		if oid == "reroll":
			reroll_idx = i
			if meta.has("price"):
				reroll_price_opt = int(meta["price"])
			if meta.has("rerolls_used"):
				rerolls_used_opt = int(meta["rerolls_used"])
			continue
		if oid == "done":
			done_idx = i
			if meta.has("reroll_price"):
				reroll_price_opt = int(meta["reroll_price"])
			if meta.has("rerolls_used"):
				rerolls_used_opt = int(meta["rerolls_used"])
			continue
		var offer = {
			"index": i,
			"kind": str(meta.get("kind", "item")),
			"id": str(meta.get("id", "")),
			"price": int(meta.get("price", 0)),
			"locked": bool(meta.get("locked", false)),
			"can_buy": bool(meta.get("can_buy", false)),
			"would_combine": bool(meta.get("would_combine", false)),
			"advisor_score": float(meta.get("advisor_score", 0.0)),
			"effects": meta.get("effects", [])
		}
		if meta.has("weapon_id"):
			offer["weapon_id"] = str(meta["weapon_id"])
		if meta.has("tier"):
			offer["tier"] = int(meta["tier"])
		if meta.has("type"):
			offer["type"] = str(meta["type"])
		if meta.has("sets"):
			offer["sets"] = meta["sets"]
		if meta.has("scaling"):
			offer["scaling"] = meta["scaling"]
		offers.push_back(offer)
		offer_indices[i] = true

	var reroll_price = int(ctx.get("reroll_price", reroll_price_opt))
	var rerolls_used = int(ctx.get("rerolls_used", rerolls_used_opt))
	var can_reroll = reroll_idx >= 0
	if ctx.has("can_reroll"):
		can_reroll = _truthy(ctx["can_reroll"]) and reroll_idx >= 0
	var pi = int(ctx.get("player", 0))
	var build_state = StateSerializer.serialize_build_state(pi, _last_wave_info)
	var payload = {
		"type": "decide_shop",
		"player_index": pi,
		"build_state": build_state,
		"reroll_price": reroll_price,
		"rerolls_used": rerolls_used,
		"can_reroll": can_reroll,
		"min_buy": float(ctx.get("min_buy", 2.0)),
		"reroll_keep": int(ctx.get("reroll_keep", 5)),
		"max_rerolls": int(ctx.get("max_rerolls", 15)),
		"gold_floor": int(ctx.get("gold_floor", 0)),
		"unlocked_slots": int(ctx.get("unlocked_slots", -1)),
		"offers": offers
	}
	var resp = request_sync(payload, 1500)
	if resp.empty():
		return -1
	var action = str(resp.get("action", ""))
	if action == "go":
		return done_idx
	if action == "reroll":
		if reroll_idx < 0 or not can_reroll:
			return -1
		return reroll_idx
	if action == "buy" or action == "lock":
		var idx = int(resp.get("index", -1))
		if idx < 0 or idx >= options.size():
			return -1
		if not offer_indices.has(idx):
			return -1
		var o2 = options[idx]
		if typeof(o2) != TYPE_DICTIONARY:
			return -1
		var meta2 = o2.get("meta", {})
		if typeof(meta2) != TYPE_DICTIONARY:
			return -1
		var oid2 = str(o2.get("id", ""))
		if action == "buy":
			if not bool(meta2.get("can_buy", false)):
				return -1
			if not oid2.begins_with("buy"):
				return -1
			return idx
		else:
			if bool(meta2.get("can_buy", true)):
				return -1
			if bool(meta2.get("locked", false)):
				return -1
			if not oid2.begins_with("lock"):
				return -1
			return idx
	return -1


func _decide_upgrade(options: Array, ctx: Dictionary) -> int:
	var offers: Array = []
	var offer_indices: Dictionary = {}
	var reroll_idx = -1
	var reroll_price_opt = 0
	var rerolls_used_opt = 0
	var meta_reroll_flag = true
	for i in range(options.size()):
		var o = options[i]
		if typeof(o) != TYPE_DICTIONARY:
			continue
		var oid = str(o.get("id", ""))
		var meta = o.get("meta", {})
		if typeof(meta) != TYPE_DICTIONARY:
			meta = {}
		if oid == "reroll":
			reroll_idx = i
			if meta.has("price"):
				reroll_price_opt = int(meta["price"])
			if meta.has("rerolls_used"):
				rerolls_used_opt = int(meta["rerolls_used"])
			if meta.has("can_reroll"):
				meta_reroll_flag = _truthy(meta["can_reroll"])
			continue
		var offer = {
			"index": i,
			"id": oid,
			"tier": int(meta.get("tier", 0)),
			"advisor_score": float(meta.get("advisor_score", 0.0)),
			"effects": meta.get("effects", [])
		}
		if meta.has("can_pick"):
			offer["can_pick"] = _truthy(meta["can_pick"])
		offers.push_back(offer)
		offer_indices[i] = true
	var reroll_price = int(ctx.get("reroll_price", reroll_price_opt))
	var rerolls_used = int(ctx.get("rerolls_used", rerolls_used_opt))
	var can_reroll = reroll_idx >= 0 and meta_reroll_flag
	if ctx.has("can_reroll"):
		can_reroll = _truthy(ctx["can_reroll"]) and can_reroll
	var pi = int(ctx.get("player", 0))
	var build_state = StateSerializer.serialize_build_state(pi, _last_wave_info)
	var payload = {
		"type": "decide_upgrade",
		"player_index": pi,
		"build_state": build_state,
		"reroll_price": reroll_price,
		"rerolls_used": rerolls_used,
		"can_reroll": can_reroll,
		"offers": offers
	}
	var resp = request_sync(payload, 1500)
	if resp.empty():
		return -1
	var action = str(resp.get("action", ""))
	if action == "reroll":
		if reroll_idx < 0 or not can_reroll:
			return -1
		return reroll_idx
	if action == "pick":
		var idx = int(resp.get("index", -1))
		if offer_indices.has(idx):
			return idx
	return -1


func _decide_crate(options: Array, ctx: Dictionary) -> int:
	var take_idx = -1
	var discard_idx = -1
	var item_meta: Dictionary = {}
	for i in range(options.size()):
		var o = options[i]
		if typeof(o) != TYPE_DICTIONARY:
			continue
		var oid = str(o.get("id", ""))
		if oid == "take":
			take_idx = i
		elif oid == "discard" or oid == "recycle":
			discard_idx = i
		var meta = o.get("meta", {})
		if typeof(meta) == TYPE_DICTIONARY and not meta.empty():
			var candidate = meta
			if meta.has("item") and typeof(meta["item"]) == TYPE_DICTIONARY:
				candidate = meta["item"]
			if (oid == "take" or item_meta.empty()) and not candidate.empty():
				item_meta = candidate.duplicate(true)
	var item_req = {
		"kind": str(item_meta.get("kind", "item")),
		"id": str(item_meta.get("id", "")),
		"tier": int(item_meta.get("tier", 0)),
		"recycle_gold": int(item_meta.get("recycle_gold", 0)),
		"advisor_score": float(item_meta.get("advisor_score", 0.0)),
		"effects": item_meta.get("effects", [])
	}
	for key in ["weapon_id", "type", "sets", "scaling", "base_damage", "cooldown", "range"]:
		if item_meta.has(key):
			item_req[key] = item_meta[key]
	var pi = int(ctx.get("player", 0))
	var build_state = StateSerializer.serialize_build_state(pi, _last_wave_info)
	var payload = {
		"type": "decide_crate",
		"player_index": pi,
		"build_state": build_state,
		"item": item_req
	}
	var resp = request_sync(payload, 1500)
	if resp.empty():
		return -1
	var action = str(resp.get("action", ""))
	if action == "take":
		if take_idx >= 0:
			return take_idx
	elif action == "recycle" or action == "discard":
		if discard_idx >= 0:
			return discard_idx
	return -1


# ---------------------------------------------------------------------------
# Optional unattended autoloop menu watcher
# ---------------------------------------------------------------------------

func _is_end_run_scene(scene) -> bool:
	if scene == null:
		return false
	var fname = str(scene.filename).to_lower() if ("filename" in scene) else ""
	var sname = str(scene.name).to_lower()
	if fname.find("end_run") >= 0 or fname.find("endrun") >= 0:
		return true
	if sname.find("endrun") >= 0 or sname.find("end_run") >= 0:
		return true
	return false


func _collect_buttons(node, out: Array) -> void:
	if node == null:
		return
	if node is BaseButton:
		out.push_back(node)
	for c in node.get_children():
		_collect_buttons(c, out)


func _button_ready(b) -> bool:
	if b == null or not is_instance_valid(b):
		return false
	if b is CanvasItem and not b.is_visible_in_tree():
		return false
	if ("disabled" in b) and bool(b.disabled):
		return false
	return true


func _find_button(scene, name_candidates: Array, text_keywords: Array):
	var btns: Array = []
	_collect_buttons(scene, btns)
	for wanted in name_candidates:
		var w = str(wanted).to_lower()
		for b in btns:
			if b == null or not is_instance_valid(b):
				continue
			if str(b.name).to_lower() == w and _button_ready(b):
				return b
	for b in btns:
		if b == null or not is_instance_valid(b):
			continue
		if not _button_ready(b):
			continue
		var txt = ""
		if "text" in b:
			txt = str(b.text).to_lower()
		for kw in text_keywords:
			if txt.find(str(kw).to_lower()) >= 0:
				return b
	return null


func _press_button(b) -> void:
	if b == null or not is_instance_valid(b):
		return
	if b.has_signal("pressed"):
		b.emit_signal("pressed")
	elif b.has_method("_pressed"):
		b.call("_pressed")


func _find_node_with_method(node, method_name: String):
	if node == null or not is_instance_valid(node):
		return null
	if node.has_method(method_name):
		if not (node is CanvasItem) or node.is_visible_in_tree():
			return node
	for c in node.get_children():
		var found = _find_node_with_method(c, method_name)
		if found != null:
			return found
	return null


func _find_visible_node_by_name(node, wanted_lower: String):
	if node == null or not is_instance_valid(node):
		return null
	if str(node.name).to_lower() == wanted_lower:
		if not (node is CanvasItem) or node.is_visible_in_tree():
			return node
	for c in node.get_children():
		var found = _find_visible_node_by_name(c, wanted_lower)
		if found != null:
			return found
	return null


func _try_inplace_end_run_restart(tree_root) -> bool:
	if tree_root == null:
		return false
	# Step A: Decline Retry Wave confirmation inside Main so defeat advances to MenuEndRun/EndRun.
	var retry_box = _find_visible_node_by_name(tree_root, "retry_wavecontainer")
	if retry_box != null:
		var cancel_btn = _find_button(retry_box,
			["cancelbutton", "cancel_button", "nobutton", "no_button"],
			["no", "否", "cancel", "取消"])
		if cancel_btn != null:
			print("BOTLOG ML autoloop retry_wave_decline click=%s" % str(cancel_btn.name))
			_press_button(cancel_btn)
			_autoloop_last_action_ms = OS.get_ticks_msec()
			return true
	# Step B: Dismiss MenuEndRun overlay inside Main (KilledByContainer + OkButton) -> loads EndRun scene.
	var menu_end = _find_visible_node_by_name(tree_root, "menuendrun")
	if menu_end == null:
		var kb = _find_visible_node_by_name(tree_root, "killedbycontainer")
		if kb != null:
			menu_end = kb.get_parent()
	if menu_end != null:
		var ok_btn = _find_button(menu_end,
			["okbutton", "ok_button", "continuebutton", "continue_button"],
			["ok", "确定", "continue", "继续"])
		if ok_btn != null:
			print("BOTLOG ML autoloop menu_end_run click=%s" % str(ok_btn.name))
			_press_button(ok_btn)
			_autoloop_last_action_ms = OS.get_ticks_msec()
			return true
	# Step C: On EndRun / CoopEndRun, always start a New Run (returns to CharacterSelection to cycle chars).
	for mname in ["_on_NewRunButton_pressed", "_on_ExitButton_pressed"]:
		var target = _find_node_with_method(tree_root, mname)
		if target != null:
			print("BOTLOG ML autoloop end_run_method=%s node=%s" % [mname, str(target.name)])
			target.call_deferred(mname)
			_autoloop_last_action_ms = OS.get_ticks_msec()
			return true
	var pr_btn = _find_button(tree_root,
		["newrunbutton", "new_run_button", "exitbutton", "exit_button", "mainmenubutton", "main_menu_button"],
		["new run", "main menu", "主菜单", "开始新游戏", "新游戏"])
	if pr_btn != null:
		print("BOTLOG ML autoloop post_run click=%s" % str(pr_btn.name))
		_press_button(pr_btn)
		_autoloop_last_action_ms = OS.get_ticks_msec()
		return true
	return false


func _autoloop_tick(now: int) -> void:
	if not enabled or not _autoloop:
		return
	if OnlineCompat.is_online(self):
		return
	var tree = get_tree()
	if tree == null:
		return
	var scene = tree.current_scene
	var tree_root = tree.root
	# Some boot / ModLoader transitions leave current_scene pointing at Pause
	# while TitleScreen or EndRun is attached directly under /root.
	if scene != null and tree_root != null:
		var sf = str(scene.filename).to_lower() if ("filename" in scene) else ""
		var sn = str(scene.name).to_lower()
		if sf.find("pause") >= 0 or sn == "pause":
			for rc in tree_root.get_children():
				var rfn = str(rc.filename).to_lower() if ("filename" in rc) else ""
				var rsn = str(rc.name).to_lower()
				if rfn.find("title_screen") >= 0 or rsn.find("titlescreen") >= 0 or rfn.find("hextech_skin_selection") >= 0 or rsn.find("hextechskinselection") >= 0 or _is_end_run_scene(rc):
					scene = rc
					break
	if scene == null:
		return
	var sid = scene.get_instance_id()
	if sid != _autoloop_scene_id:
		_autoloop_scene_id = sid
		_autoloop_scene_since_ms = now
		print("BOTLOG ML scene_enter name=%s file=%s" % [str(scene.name), str(scene.filename) if ("filename" in scene) else ""])
		return
	var settle_ms = 250 if _headless_render else 1200
	var cooldown_ms = 350 if _headless_render else 2000
	var post_end_ms = 400 if _headless_render else 1400
	if now - _autoloop_scene_since_ms < settle_ms:
		return
	if now - _autoloop_last_action_ms < cooldown_ms:
		return
	# Never recursively walk tree.root on every frame during active wave combat.
	var scan_interval = 1000 if _in_wave else 250
	if _post_run_end_ms <= 0 and (now - _autoloop_last_scan_ms < scan_interval):
		return
	_autoloop_last_scan_ms = now
	var fname = str(scene.filename).to_lower() if ("filename" in scene) else ""
	var sname = str(scene.name).to_lower()
	if _in_wave and _post_run_end_ms <= 0 and (fname.find("main.tscn") >= 0 or sname == "main"):
		return
	# Check confirmation popups first (e.g. "Overwrite current run?" on StartButton),
	# never clicking ConfirmButton inside Retry_WaveContainer.
	if tree_root != null:
		var confirm_btn = _find_button(tree_root,
			["yesbutton", "yes_button", "confirmbutton", "confirm_button"],
			[])
		if confirm_btn != null:
			var p = confirm_btn.get_parent()
			var in_popup = false
			var is_retry_wave = false
			while p != null:
				var pn = str(p.name).to_lower()
				if pn.find("retry_wave") >= 0:
					is_retry_wave = true
					break
				if pn.find("confirm") >= 0 or pn.find("popup") >= 0 or pn.find("dialog") >= 0:
					in_popup = true
					break
				p = p.get_parent()
			if in_popup and not is_retry_wave:
				print("BOTLOG ML autoloop popup click=%s" % str(confirm_btn.name))
				_press_button(confirm_btn)
				_autoloop_last_action_ms = OS.get_ticks_msec()
				return
	if fname.find("character_selection") >= 0 or sname.find("characterselection") >= 0 \
			or fname.find("title_screen") >= 0 or sname.find("titlescreen") >= 0 \
			or fname.find("main_menu") >= 0 or sname.find("mainmenu") >= 0:
		_post_run_end_ms = 0
	if tree_root != null and (
		(_post_run_end_ms > 0 and now - _post_run_end_ms >= post_end_ms) \
		or _find_visible_node_by_name(tree_root, "retry_wavecontainer") != null \
		or _find_visible_node_by_name(tree_root, "killedbycontainer") != null
	):
		if _try_inplace_end_run_restart(tree_root):
			return
	if fname.find("pause") >= 0 or sname.find("pause") >= 0:
		var pbtn = _find_button(scene,
			["resumebutton", "resume_button", "continuebutton", "startbutton"],
			["resume", "continue", "继续", "start", "开始"])
		if pbtn != null:
			print("BOTLOG ML autoloop pause click=%s" % str(pbtn.name))
			_press_button(pbtn)
			_autoloop_last_action_ms = OS.get_ticks_msec()
			return
		elif _autoloop_logged_scene_id != sid:
			_autoloop_logged_scene_id = sid
			var pdbg: Array = []
			_collect_buttons(scene, pdbg)
			var pnames: Array = []
			for b in pdbg:
				if _button_ready(b):
					pnames.push_back("%s(%s)" % [str(b.name), str(b.text) if ("text" in b) else ""])
			var rnames: Array = []
			if tree_root != null:
				for rc in tree_root.get_children():
					rnames.push_back(str(rc.name))
			print("BOTLOG ML autoloop pause ready_btns=%s root_children=%s" % [str(pnames), str(rnames)])
	elif fname.find("title_screen") >= 0 or fname.find("main_menu") >= 0 \
			or sname.find("titlescreen") >= 0 or sname.find("title_screen") >= 0 \
			or sname.find("mainmenu") >= 0 or sname.find("main_menu") >= 0:
		var btn = _find_button(scene,
			["startbutton", "start_button", "newrunbutton", "new_run_button", "start"],
			["start", "new run", "开始", "开始游戏", "新游戏"])
		if btn != null:
			print("BOTLOG ML autoloop scene=%s click=%s" % [sname, str(btn.name)])
			_press_button(btn)
			_autoloop_last_action_ms = OS.get_ticks_msec()
			return
		elif _autoloop_logged_scene_id != sid:
			_autoloop_logged_scene_id = sid
			var dbg_btns: Array = []
			_collect_buttons(scene, dbg_btns)
			var names: Array = []
			for b in dbg_btns:
				if _button_ready(b):
					var bt = str(b.text) if ("text" in b) else ""
					names.push_back("%s(%s)" % [str(b.name), bt])
			print("BOTLOG ML autoloop no-btn scene=%s file=%s ready_btns=%s" % [sname, fname, str(names)])
	elif fname.find("hextech_skin_selection") >= 0 or sname.find("hextechskinselection") >= 0:
		if scene.has_method("_get_inventories") and scene.has_method("_on_element_pressed"):
			var invs = scene.call("_get_inventories")
			if invs is Array and invs.size() > 0 and invs[0] != null:
				for el in invs[0].get_children():
					if el is InventoryElement and el.item != null and not bool(el.is_special):
						var skin_id = str(el.item.my_id) if ("my_id" in el.item) else str(el.name)
						print("BOTLOG ML autoloop hextech_skin click=%s" % skin_id)
						scene.call("_on_element_pressed", el, 0)
						_autoloop_last_action_ms = OS.get_ticks_msec()
						return
	elif _is_end_run_scene(scene):
		if _try_inplace_end_run_restart(scene if tree_root == null else tree_root):
			return
		if _autoloop_logged_scene_id != sid:
			_autoloop_logged_scene_id = sid
			var edbg: Array = []
			_collect_buttons(scene, edbg)
			var enames: Array = []
			for b in edbg:
				if _button_ready(b):
					enames.push_back("%s(%s)" % [str(b.name), str(b.text) if ("text" in b) else ""])
			print("BOTLOG ML autoloop end_run no-btn ready_btns=%s" % str(enames))
	elif now - _autoloop_scene_since_ms >= 8000:
		# Safe fallback for unexpected unlock / notice modals after 8s stall.
		var is_known = fname.find("main.tscn") >= 0 or sname == "main" \
			or fname.find("shop") >= 0 or sname.find("shop") >= 0 \
			or fname.find("selection") >= 0 or sname.find("selection") >= 0
		if not is_known:
			var fbtn = _find_button(scene,
				["continuebutton", "closebutton", "okbutton", "confirmbutton"],
				["continue", "close", "ok", "confirm", "继续", "关闭", "确定"])
			if fbtn != null:
				print("BOTLOG ML autoloop fallback scene=%s click=%s" % [sname, str(fbtn.name)])
				_press_button(fbtn)
				_autoloop_last_action_ms = OS.get_ticks_msec()

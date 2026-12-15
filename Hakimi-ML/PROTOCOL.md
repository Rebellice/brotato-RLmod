# Hakimi-ML NDJSON TCP Protocol (v1)

Transport: TCP `127.0.0.1:18765`, UTF-8 newline-delimited JSON (`\n` per message).
Every request includes `"type": string`, `"req_id": int`, and `"run_id": string` (except `hello`).
Every decision response echoes `"req_id": int` and `"type": "decision"`.

---

## 1. Handshake & Run Lifecycle

### 1.1 `hello` (Godot -> Python)
```json
{
  "type": "hello",
  "req_id": 1,
  "protocol_version": 1,
  "mod_version": "4.0.0",
  "hextech_installed": true
}
```
Response (`config`):
```json
{
  "type": "config",
  "req_id": 1,
  "mode": "collect",
  "time_scale": 4.0,
  "autoloop": true,
  "collect_combat": false,
  "target_chars": ["character_well_rounded", "character_brawler", "character_mage"],
  "target_danger": 5
}
```

### 1.2 `run_start` (Godot -> Python, fire-and-forget or acked)
```json
{
  "type": "run_start",
  "run_id": "1765780000-1234",
  "character_id": "character_brawler",
  "danger": 5,
  "starting_weapon": "weapon_fist_1",
  "hextech_installed": true,
  "time_scale": 4.0
}
```

### 1.3 `wave_end` (Godot -> Python)
```json
{
  "type": "wave_end",
  "run_id": "1765780000-1234",
  "wave": 3,
  "result": "ok",
  "damage_taken": 12.0,
  "hits_taken": 2,
  "death_time": -1.0,
  "gold_before": 15,
  "gold_after": 118,
  "gold_earned": 103,
  "wall_sec": 7.6,
  "sim_sec": 30.0,
  "phys_ticks": 1800,
  "effective_speedup": 3.95,
  "phys_fps": 60.0,
  "build_state": { ... }
}
```

### 1.4 `run_end` (Godot -> Python)
```json
{
  "type": "run_end",
  "run_id": "1765780000-1234",
  "won": false,
  "final_wave": 14,
  "character_id": "character_brawler",
  "danger": 5,
  "total_wall_sec": 142.3,
  "total_sim_sec": 560.0,
  "avg_speedup": 3.94,
  "final_build_state": { ... }
}
```

---

## 2. Canonical `BuildState` Object

Included in every `decide_*` request and `wave_end`/`run_end`:
```json
{
  "character_id": "character_brawler",
  "wave": 4,
  "danger": 5,
  "gold": 145,
  "hp_cur": 34,
  "hp_max": 34,
  "stats": {
    "stat_max_hp": 14,
    "stat_hp_regen": 2,
    "stat_lifesteal": 3,
    "stat_damage": 5,
    "stat_melee_damage": 6,
    "stat_ranged_damage": 0,
    "stat_elemental_damage": 0,
    "stat_attack_speed": 25,
    "stat_crit_chance": 8,
    "stat_engineering": 0,
    "stat_range": -20,
    "stat_armor": 3,
    "stat_dodge": 20,
    "stat_speed": 10,
    "stat_luck": 5,
    "stat_harvesting": 12,
    "stat_xp_gain": 0,
    "stat_pickup_range": 0,
    "stat_items_price": 0,
    "stat_curse": 0
  },
  "weapons": [
    {
      "my_id": "weapon_fist_1",
      "weapon_id": "weapon_fist",
      "tier": 0,
      "type": "melee",
      "sets": ["set_unarmed"],
      "base_damage": 8.0,
      "cooldown": 0.65,
      "range": 125.0,
      "scaling": [["stat_melee_damage", 1.0]]
    }
  ],
  "weapon_slots": 6,
  "items": {"item_fertilizer": 1, "item_coffee": 2},
  "hextech": [
    {"id": "silver_berserker_pride", "tier": "silver", "stacks": 1}
  ],
  "next_wave": {
    "wave": 5,
    "is_elite": false,
    "is_boss": false,
    "is_horde": false
  },
  "last_wave": {
    "damage_taken": 6.0,
    "hits_taken": 1,
    "gold_earned": 78
  }
}
```

---

## 3. Decision Requests & Responses

### 3.1 `decide_hextech`
Request:
```json
{
  "type": "decide_hextech",
  "req_id": 10,
  "run_id": "1765780000-1234",
  "player_index": 0,
  "build_state": { ... },
  "tier": "gold",
  "rerolls_left": 2,
  "rebuild_pick": false,
  "offers": [
    {"index": 0, "id": "gold_apex_inventor", "tier": "gold", "can_reroll": true, "can_pick": true},
    {"index": 1, "id": "gold_chain_reaction", "tier": "gold", "can_reroll": true, "can_pick": true},
    {"index": 2, "id": "gold_bone_plating", "tier": "gold", "can_reroll": true, "can_pick": true}
  ]
}
```
Response:
```json
{
  "type": "decision",
  "req_id": 10,
  "action": "pick",
  "index": 2,
  "explore": false,
  "score": 0.74
}
```
(`action` is `"pick"` or `"reroll"`; `index` is card index `0..offers.size()-1`.)

### 3.2 `decide_shop`
Request:
```json
{
  "type": "decide_shop",
  "req_id": 11,
  "run_id": "1765780000-1234",
  "player_index": 0,
  "build_state": { ... },
  "reroll_price": 6,
  "rerolls_used": 1,
  "can_reroll": true,
  "offers": [
    {
      "index": 0,
      "kind": "weapon",
      "id": "weapon_fist_2",
      "weapon_id": "weapon_fist",
      "tier": 1,
      "type": "melee",
      "sets": ["set_unarmed"],
      "price": 24,
      "locked": false,
      "can_buy": true,
      "would_combine": true,
      "advisor_score": 105.0,
      "effects": [["stat_melee_damage", 1.0]]
    },
    {
      "index": 1,
      "kind": "item",
      "id": "item_weird_food",
      "tier": 0,
      "price": 15,
      "locked": false,
      "can_buy": true,
      "would_combine": false,
      "advisor_score": 4.2,
      "effects": [["stat_consumable_heal", 2.0], ["stat_dodge", -2.0]]
    }
  ]
}
```
Response:
```json
{
  "type": "decision",
  "req_id": 11,
  "action": "buy",
  "index": 0,
  "explore": false
}
```
(`action` in `["buy", "lock", "reroll", "go"]`.)

### 3.3 `decide_upgrade`
Request:
```json
{
  "type": "decide_upgrade",
  "req_id": 12,
  "run_id": "1765780000-1234",
  "player_index": 0,
  "build_state": { ... },
  "reroll_price": 3,
  "can_reroll": true,
  "offers": [
    {"index": 0, "id": "upgrade_max_hp_2", "tier": 1, "advisor_score": 8.5, "effects": [["stat_max_hp", 6.0]]}
  ]
}
```
Response: `{"type": "decision", "req_id": 12, "action": "pick", "index": 0}` (`"pick"` or `"reroll"`).

### 3.4 `decide_crate`
Request:
```json
{
  "type": "decide_crate",
  "req_id": 13,
  "run_id": "1765780000-1234",
  "player_index": 0,
  "build_state": { ... },
  "item": {
    "kind": "item",
    "id": "item_lumberjack_shirt",
    "tier": 0,
    "recycle_gold": 12,
    "advisor_score": 5.0,
    "effects": []
  }
}
```
Response: `{"type": "decision", "req_id": 13, "action": "take"}` (`"take"` or `"recycle"`).

### 3.5 `decide_menu` (Character / Weapon / Difficulty auto-loop)
Request:
```json
{
  "type": "decide_menu",
  "req_id": 2,
  "kind": "character",
  "options": [{"index": 0, "id": "character_well_rounded"}, {"index": 1, "id": "character_brawler"}]
}
```
Response: `{"type": "decision", "req_id": 2, "action": "pick", "index": 1}`.

### 3.6 `combat_step` (Optional, when `collect_combat == true` or Phase 2 active)
Request:
```json
{
  "type": "combat_step",
  "req_id": 500,
  "run_id": "1765780000-1234",
  "wave": 3,
  "sim_time": 12.4,
  "global_ctx": [ ... ],
  "cand_feats": [[ ... ]],
  "arbiter_costs": [ ... ],
  "chosen_idx": 4,
  "hp_cur": 30.0,
  "hp_max": 34.0
}
```
Response (when inference disabled): `{"type": "ack", "req_id": 500}` or with residual: `{"type": "combat_decision", "req_id": 500, "residuals": [ ... ]}`.

"""Lightweight physical sanity probe for BuildRLNet checkpoints.

Checks two things after each training round (read-only, ~0.2s):
1. Marginal Q(s + delta) - Q(s) across all 16 upgrade stats on real/canonical
   states — flags any pure-positive stat whose slope turned widely negative.
2. Take-vs-recycle Q difference for iconic mechanism/script items and truly
   empty item_tumor.
"""

from __future__ import annotations

import copy
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from .catalog import HextechCatalog
from .dataset import INT_FEATURE_KEYS, apply_effects_to_state
from .features import apply_hypothetical_shop_offer, encode_build_state, stack_encoded

PROBE_UPGRADES: tuple[tuple[str, float, bool], ...] = (
    ("stat_armor", 1.0, True),
    ("stat_max_hp", 3.0, True),
    ("stat_attack_speed", 5.0, True),
    ("stat_damage", 5.0, True),
    ("stat_speed", 3.0, True),
    ("stat_dodge", 3.0, True),
    ("stat_hp_regen", 2.0, True),
    ("stat_lifesteal", 1.0, True),
    ("stat_harvesting", 5.0, True),
    ("stat_luck", 5.0, True),
    ("stat_crit_chance", 3.0, True),
    ("stat_melee_damage", 2.0, True),
    ("stat_ranged_damage", 2.0, True),
    ("stat_elemental_damage", 1.0, True),
    ("stat_engineering", 2.0, True),
    ("stat_range", 15.0, False),  # Unconstrained (melee swing travel-time tradeoff)
)

PROBE_CRATE_ITEMS: tuple[str, ...] = (
    "item_tardigrade",
    "item_giant_belt",
    "item_crown",
    "item_mirror",
    "item_scared_sausage",
    "item_turret",
    "item_bag",
    "item_coupon",
    "item_tumor",
)


def canonical_probe_states() -> list[dict[str, Any]]:
    """Deterministic W1/W5/W10/W15/W19 states across the 3 core characters."""
    templates = [
        (1, 50, 12, 0, 0, 5, 0, 0, "character_brawler", "weapon_fist_1"),
        (5, 130, 26, 2, 0, 12, 5, 15, "character_brawler", "weapon_fist_2"),
        (10, 320, 48, 6, 8, 22, 10, 25, "character_well_rounded", "weapon_smg_2"),
        (15, 420, 72, 10, 18, 38, 18, 35, "character_mage", "weapon_wand_3"),
        (19, 550, 95, 13, 25, 55, 22, 42, "character_well_rounded", "weapon_rail_gun_3"),
    ]
    out: list[dict[str, Any]] = []
    for wave, gold, hp, arm, atk_spd, dmg, spd, dodge, char_id, wid in templates:
        out.append(
            {
                "character_id": char_id,
                "danger": 6,
                "wave": wave,
                "gold": gold,
                "hp_cur": hp,
                "hp_max": hp,
                "weapon_slots": 6,
                "stats": {
                    "stat_max_hp": hp,
                    "stat_armor": arm,
                    "stat_attack_speed": atk_spd,
                    "stat_damage": dmg,
                    "stat_speed": spd,
                    "stat_dodge": dodge,
                    "stat_crit_chance": wave,
                    "stat_hp_regen": max(0, wave // 3),
                    "stat_lifesteal": max(0, wave // 5),
                    "stat_harvesting": wave * 2,
                    "stat_luck": wave * 2,
                    "stat_melee_damage": wave if char_id == "character_brawler" else 0,
                    "stat_ranged_damage": wave if char_id == "character_well_rounded" else 0,
                    "stat_elemental_damage": wave if char_id == "character_mage" else 0,
                    "stat_engineering": 0,
                    "stat_range": 0,
                    "stat_items_price": 0,
                    "stat_curse": 0,
                    "stat_levels": wave + 1,
                },
                "weapons": [
                    {
                        "my_id": wid,
                        "weapon_id": wid.rsplit("_", 1)[0],
                        "tier": max(0, min(3, wave // 5)),
                        "base_damage": 12.0,
                        "cooldown": 0.4,
                        "range": 200.0,
                        "type": "melee" if char_id == "character_brawler" else "ranged",
                        "scaling": [["stat_damage", 0.5]],
                        "sets": [],
                    }
                ]
                * min(6, 2 + wave // 3),
                "items": {},
                "hextech": [],
            }
        )
    return out


def _eval_q_twin(
    models: Sequence[torch.nn.Module],
    states: Sequence[Mapping[str, Any]],
    catalog: HextechCatalog,
    device: torch.device,
) -> np.ndarray:
    encoded = [encode_build_state(s, catalog) for s in states]
    stacked = stack_encoded(encoded)
    batch = {
        k: torch.from_numpy(np.ascontiguousarray(v)).to(
            device=device,
            dtype=torch.long if k in INT_FEATURE_KEYS else torch.float32,
        )
        for k, v in stacked.items()
    }
    qs = []
    with torch.no_grad():
        for m in models:
            m.eval()
            out = m(batch)
            q = 0.5 * (out["q1"] + out["q2"])
            qs.append(q.detach().cpu().numpy().reshape(-1))
    return np.mean(np.stack(qs, axis=0), axis=0)


def run_physical_sanity_probe(
    models: Sequence[torch.nn.Module],
    catalog: HextechCatalog,
    device: torch.device,
    states: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    probe_states = list(states) if states else canonical_probe_states()
    if not models or not probe_states:
        return {"stats": {}, "crates": {}, "alerts": []}

    base_q = _eval_q_twin(models, probe_states, catalog, device)
    stat_report: dict[str, dict[str, Any]] = {}
    alerts: list[str] = []
    for stat_key, delta, constrained in PROBE_UPGRADES:
        after_states = [apply_effects_to_state(s, [[stat_key, delta]]) for s in probe_states]
        after_q = _eval_q_twin(models, after_states, catalog, device)
        diff = after_q - base_q
        neg_pct = float(100.0 * np.mean(diff < -1e-6))
        mean_dq = float(np.mean(diff))
        min_dq = float(np.min(diff))
        stat_report[stat_key] = {
            "delta": delta,
            "constrained": constrained,
            "neg_pct": round(neg_pct, 1),
            "mean_dq": round(mean_dq, 5),
            "min_dq": round(min_dq, 5),
        }
        if constrained and (neg_pct > 25.0 or mean_dq < -1e-4):
            alerts.append(f"{stat_key}+{delta:g}:neg={neg_pct:.0f}%,mean={mean_dq:+.4f}")

    # Iconic crate take - recycle check on W5 and W10 canonical states.
    crate_bases = [s for s in probe_states if int(s.get("wave", 0)) in (5, 10)] or probe_states[:2]
    crate_report: dict[str, float] = {}
    for iid in PROBE_CRATE_ITEMS:
        tk_states = [
            apply_hypothetical_shop_offer(s, {"id": iid, "kind": "item", "price": 0.0, "effects": []})
            for s in crate_bases
        ]
        rc_states = []
        for s in crate_bases:
            rs = copy.deepcopy(dict(s))
            rs["gold"] = float(rs.get("gold", 0) or 0) + 15.0
            rc_states.append(rs)
        q_tk = _eval_q_twin(models, tk_states, catalog, device)
        q_rc = _eval_q_twin(models, rc_states, catalog, device)
        crate_report[iid] = round(float(np.mean(q_tk - q_rc)), 4)

    return {"stats": stat_report, "crates": crate_report, "alerts": alerts}


def format_sanity_probe_summary(probe: Mapping[str, Any]) -> str:
    alerts = probe.get("alerts") or []
    crates = probe.get("crates") or {}
    c_str = " ".join(
        f"{k.replace('item_', '')[:5]}={v:+.3f}" for k, v in list(crates.items())[:6]
    )
    if alerts:
        return f"[sanity_probe] ALERT({len(alerts)}): {', '.join(alerts)} | crate(tk-rc): {c_str}"
    return f"[sanity_probe] OK (0 constrained stat neg alerts) | crate(tk-rc): {c_str}"

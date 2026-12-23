"""Pure Pasha advisor policy for Stage-1 vanilla/no-Hextech demonstration collection.

Follows the exact ``advisor_score`` emitted by ``Hakimi-AutoCombat/shopping/shop_advisor.gd``
with zero Hextech synergy bonuses and zero exploration noise, while emitting exact
protocol actions (``buy`` / ``lock`` / ``reroll`` / ``go`` / ``pick`` / ``take`` /
``recycle``) so every recorded transition aligns cleanly with offline/online RL training.
"""

from __future__ import annotations

import math
import random
import re
import threading
from typing import Any, Mapping, Sequence

from .collector_policy import DEFAULT_TARGET_CHARS


def _finite(value: Any, default: float = 0.0) -> float:
    try:
        res = float(value)
    except (TypeError, ValueError):
        return default
    return res if math.isfinite(res) else default


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value != 0
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


class PurePashaPolicy:
    """Deterministic wrapper around the game-side ShopAdvisor scores."""

    def __init__(
        self,
        *,
        target_chars: Sequence[str] | None = None,
        target_danger: int = 6,
        explore_weapons: bool = False,
        seed: int | None = None,
    ) -> None:
        self.target_chars = list(target_chars) if target_chars else list(DEFAULT_TARGET_CHARS)
        self.target_danger = int(target_danger)
        self.explore_weapons = bool(explore_weapons)
        self.rng = random.Random(seed)
        self._char_cycle = 0
        self._char_lock = threading.Lock()

    @staticmethod
    def _offer_index(offer: Mapping[str, Any], pos: int) -> int:
        if "index" in offer:
            try:
                return int(offer["index"])
            except (TypeError, ValueError):
                pass
        return int(pos)

    def decide_shop(self, req: Mapping[str, Any]) -> dict[str, Any]:
        offers_raw = req.get("offers")
        offers = [o for o in offers_raw if isinstance(o, Mapping)] if isinstance(offers_raw, list) else []
        build_state = req.get("build_state") if isinstance(req.get("build_state"), Mapping) else {}
        gold = _finite(build_state.get("gold", 0.0), 0.0)
        min_buy = _finite(req.get("min_buy", 2.0), 2.0)
        reroll_price = _finite(req.get("reroll_price", 0.0), 0.0)
        rerolls_used = int(_finite(req.get("rerolls_used", 0), 0.0))
        reroll_keep = _finite(req.get("reroll_keep", 5.0), 5.0)
        max_rerolls = int(_finite(req.get("max_rerolls", 15), 15.0))
        can_reroll = _as_bool(req.get("can_reroll", False))

        # 1) Exact ShopAdvisor buy selection: locked items get +1000 priority, must exceed min_buy.
        best_buy_idx: int | None = None
        best_buy_score = min_buy
        for pos, offer in enumerate(offers):
            if not _as_bool(offer.get("can_buy", True)):
                continue
            sc = _finite(offer.get("advisor_score", 0.0), 0.0)
            if _as_bool(offer.get("locked", False)):
                sc += 1000.0
            if sc > best_buy_score:
                best_buy_score = sc
                best_buy_idx = self._offer_index(offer, pos)

        if best_buy_idx is not None:
            return {"action": "buy", "index": int(best_buy_idx)}

        # 2) Mirror ShopAdvisor lock-and-save for strong unaffordable weapons (tier >= 2 or combine).
        best_lock_idx: int | None = None
        best_lock_score = max(min_buy, 2.0)
        for pos, offer in enumerate(offers):
            if _as_bool(offer.get("can_buy", True)):
                continue
            if _as_bool(offer.get("locked", False)):
                continue
            kind = str(offer.get("kind", "") or "").lower()
            if kind != "weapon":
                continue
            tier = int(_finite(offer.get("tier", 0), 0.0))
            would_combine = _as_bool(offer.get("would_combine", False))
            if tier < 2 and not would_combine:
                continue
            sc = _finite(offer.get("advisor_score", 0.0), 0.0)
            if sc > best_lock_score:
                best_lock_score = sc
                best_lock_idx = self._offer_index(offer, pos)

        if best_lock_idx is not None:
            return {"action": "lock", "index": int(best_lock_idx)}

        # 3) Reroll if allowed and within Pasha's keep/max_rerolls budget, else leave shop.
        free_reroll = reroll_price <= 0.0
        if can_reroll and (free_reroll or (gold - reroll_price >= reroll_keep and rerolls_used < max_rerolls)):
            return {"action": "reroll", "index": -1}

        return {"action": "go", "index": -1}

    def decide_upgrade(self, req: Mapping[str, Any]) -> dict[str, Any]:
        offers_raw = req.get("offers")
        offers = [o for o in offers_raw if isinstance(o, Mapping)] if isinstance(offers_raw, list) else []
        pickable = [
            (self._offer_index(o, pos), _finite(o.get("advisor_score", 0.0), 0.0))
            for pos, o in enumerate(offers)
            if _as_bool(o.get("can_pick", True))
        ]
        can_reroll = _as_bool(req.get("can_reroll", False))
        if not pickable:
            return {"action": "reroll" if can_reroll else "pick", "index": -1 if can_reroll else 0}
        best_idx, best_score = max(pickable, key=lambda pair: pair[1])
        if best_score < 0.0 and can_reroll:
            return {"action": "reroll", "index": -1}
        return {"action": "pick", "index": int(best_idx)}

    def decide_crate(self, req: Mapping[str, Any]) -> dict[str, Any]:
        item = req.get("item") if isinstance(req.get("item"), Mapping) else {}
        kind = str(item.get("kind", "item") or "item").lower()
        advisor = _finite(item.get("advisor_score", 0.0), 0.0)
        if kind == "weapon" and advisor < 0.0:
            return {"action": "recycle"}
        return {"action": "take"}

    def decide_hextech(self, req: Mapping[str, Any]) -> dict[str, Any]:
        # Stage 1 runs with Hextech disabled; keep a safe deterministic fallback.
        offers_raw = req.get("offers")
        offers = [o for o in offers_raw if isinstance(o, Mapping)] if isinstance(offers_raw, list) else []
        if not offers:
            return {"action": "pick", "index": 0}
        best_idx, _ = max(
            ((self._offer_index(o, pos), _finite(o.get("advisor_score", 0.0), 0.0)) for pos, o in enumerate(offers)),
            key=lambda pair: pair[1],
        )
        return {"action": "pick", "index": int(best_idx)}

    def decide_menu(self, req: Mapping[str, Any]) -> dict[str, Any]:
        kind = str(req.get("kind", "") or "").strip().lower()
        options_raw = req.get("options")
        opts = [
            (pos, o)
            for pos, o in enumerate(options_raw)
            if isinstance(o, Mapping)
        ] if isinstance(options_raw, list) else []
        if not opts:
            return {"action": "pick", "index": -1}

        if kind == "character":
            available = [
                (self._offer_index(raw, pos), str(raw.get("id", "") or ""))
                for pos, raw in opts
            ]
            with self._char_lock:
                targets = self.target_chars or list(DEFAULT_TARGET_CHARS)
                for offset in range(len(targets)):
                    target = targets[(self._char_cycle + offset) % len(targets)]
                    for idx, opt_id in available:
                        if opt_id == target:
                            self._char_cycle = (self._char_cycle + offset + 1) % max(1, len(targets))
                            return {"action": "pick", "index": int(idx)}
                idx, _ = available[self._char_cycle % len(available)]
                self._char_cycle = (self._char_cycle + 1) % max(1, len(targets))
                return {"action": "pick", "index": int(idx)}

        if kind == "weapon":
            if self.explore_weapons:
                non_trap = [(pos, raw) for pos, raw in opts if _finite(raw.get("advisor_score", 0.0), 0.0) >= 0.0]
                pool = non_trap if non_trap else opts
                pos, raw = self.rng.choice(pool)
                return {"action": "pick", "index": int(self._offer_index(raw, pos))}
            best_pos, best_raw = max(opts, key=lambda pair: _finite(pair[1].get("advisor_score", 0.0), 0.0))
            return {"action": "pick", "index": int(self._offer_index(best_raw, best_pos))}

        if kind == "difficulty":
            scored: list[tuple[int, int]] = []
            for pos, raw in opts:
                idx = self._offer_index(raw, pos)
                danger_val: int | None = None
                for key in ("danger", "difficulty", "level"):
                    if key in raw:
                        try:
                            danger_val = int(float(raw[key]))
                            break
                        except (TypeError, ValueError):
                            pass
                if danger_val is None:
                    opt_id = str(raw.get("id", "") or "")
                    match = re.search(r"(\d+)(?!.*\d)", opt_id)
                    if match:
                        danger_val = int(match.group(1))
                if danger_val is not None:
                    scored.append((danger_val, idx))
            if scored:
                exact = [idx for d, idx in scored if d == self.target_danger]
                if exact:
                    return {"action": "pick", "index": int(exact[0])}
                below = sorted((d, idx) for d, idx in scored if d <= self.target_danger)
                if below:
                    return {"action": "pick", "index": int(below[-1][1])}
                scored.sort()
                return {"action": "pick", "index": int(scored[0][1])}

        pos, raw = opts[0]
        return {"action": "pick", "index": int(self._offer_index(raw, pos))}


__all__ = ["PurePashaPolicy"]

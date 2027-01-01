"""Neural afterstate policy backed by the trained JointBuildValueNet (Brain 2)."""

from __future__ import annotations

import copy
import math
import random
import re
import threading
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from ..catalog import HextechCatalog, load_catalog
from ..dataset import apply_effects_to_state, compute_ehp
from ..features import (
    apply_hypothetical_hextech,
    apply_hypothetical_shop_offer,
    encode_build_state,
    stack_encoded,
)
from ..models.joint_value_net import JointBuildValueNet
from .collector_policy import (
    AVOID_HEXTECH_IDS,
    CHAR_WEAPON_PREFS,
    DEFAULT_TARGET_CHARS,
    DEFAULT_WEAPON_PREFS,
    CollectorPolicy,
)

INT_FEATURE_KEYS = {"char_idx", "hextech_ids", "item_mech_ids"}


def _finite(value: Any, default: float = 0.0) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(result):
        return default
    return result


def _as_bool(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return bool(value)


def _deepcopy_state(state: Mapping[str, Any]) -> dict[str, Any]:
    return copy.deepcopy(dict(state))


class NeuralAfterstatePolicy:
    """Greedy / Boltzmann afterstate policy using the joint build-value network."""

    def __init__(
        self,
        catalog: HextechCatalog | None,
        checkpoint_path: str | Path,
        device: str = "auto",
        temperature: float = 0.0,
        epsilon: float = 0.0,
        prior_blend: float = 0.20,
        target_chars: Sequence[str] | None = None,
        target_danger: int = 5,
    ) -> None:
        self.catalog = catalog if catalog is not None else load_catalog()
        self.checkpoint_path = str(checkpoint_path)
        self.device_arg = str(device)
        if self.device_arg.strip().lower() == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            resolved = torch.device(self.device_arg)
            if resolved.type == "cuda" and not torch.cuda.is_available():
                resolved = torch.device("cpu")
            self.device = resolved

        self.temperature = max(0.0, _finite(temperature, 0.0))
        self.epsilon = max(0.0, min(1.0, _finite(epsilon, 0.0)))
        self.prior_blend = _finite(prior_blend, 0.20)
        self.target_chars = (
            [str(c) for c in target_chars] if target_chars else list(DEFAULT_TARGET_CHARS)
        )
        self.target_danger = int(target_danger)
        self.rng = random.Random()

        checkpoint = torch.load(
            self.checkpoint_path, map_location="cpu", weights_only=False
        )
        if not isinstance(checkpoint, Mapping):
            raise ValueError(f"Invalid checkpoint at {self.checkpoint_path}")
        saved_kwargs = checkpoint.get("model_kwargs")
        if not isinstance(saved_kwargs, Mapping):
            saved_kwargs = {}
        num_augments = int(saved_kwargs.get("num_augments", self.catalog.num_augments))
        allowed = {
            "feat_dim",
            "d_model",
            "char_emb_dim",
            "n_heads",
            "n_layers",
            "dim_feedforward",
            "dropout",
            "w1",
            "w2",
            "w3",
            "w4",
            "w5",
        }
        kwargs = {key: saved_kwargs[key] for key in allowed if key in saved_kwargs}
        if "feat_dim" not in kwargs:
            kwargs["feat_dim"] = int(self.catalog.feat_dim)

        self.model = JointBuildValueNet(num_augments=num_augments, **kwargs)
        state_dict = checkpoint.get("model_state_dict", checkpoint)
        if not isinstance(state_dict, Mapping):
            raise ValueError(f"Checkpoint at {self.checkpoint_path} has no model_state_dict")
        self.model.load_state_dict(state_dict)
        self.model.to(self.device)
        self.model.eval()

        self._prior_policy = CollectorPolicy(
            self.catalog,
            epsilon=0.0,
            temperature=0.0,
            target_chars=self.target_chars,
            target_danger=self.target_danger,
            rng=random.Random(0),
        )
        self._char_cycle = 0
        self._char_lock = threading.Lock()

    # ------------------------------------------------------------------
    # Scoring
    # ------------------------------------------------------------------
    def _state_to_batch(self, states: Sequence[Mapping[str, Any]]) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        encoded = [encode_build_state(state, self.catalog) for state in states]
        stacked = stack_encoded(encoded)
        batch: dict[str, torch.Tensor] = {}
        for name, array in stacked.items():
            tensor = torch.from_numpy(np.ascontiguousarray(array))
            if name in INT_FEATURE_KEYS:
                tensor = tensor.to(device=self.device, dtype=torch.long)
            else:
                tensor = tensor.to(device=self.device, dtype=torch.float32)
            batch[name] = tensor
        ehp = torch.tensor(
            [compute_ehp(state) for state in states],
            dtype=torch.float32,
            device=self.device,
        )
        return batch, ehp

    def score_states(self, states: Sequence[Mapping[str, Any]]) -> np.ndarray:
        """Batch-score BuildState dicts in one forward pass using V_psi."""
        state_list = list(states)
        if not state_list:
            return np.zeros((0,), dtype=np.float32)
        batch, ehp = self._state_to_batch(state_list)
        with torch.no_grad():
            outputs = self.model(batch)
            values = self.model.composite_value(outputs, ehp)
        return np.asarray(values.detach().cpu().numpy(), dtype=np.float32).reshape(-1)

    def _scan_states(self, states: Sequence[Mapping[str, Any]]) -> torch.Tensor:
        state_list = list(states)
        if not state_list:
            return torch.zeros((0,), dtype=torch.float32, device=self.device)
        batch, ehp = self._state_to_batch(state_list)
        with torch.no_grad():
            outputs = self.model(batch)
            values = self.model.composite_value(outputs, ehp)
        return values.to(dtype=torch.float32)

    def _normalize_prior(self, raw: Sequence[float]) -> list[float]:
        clean = [_finite(v, 0.0) for v in raw]
        if not clean:
            return []
        lo = min(clean)
        hi = max(clean)
        if hi - lo <= 1e-8:
            return [0.0 for _ in clean]
        return [(v - lo) / (hi - lo) for v in clean]

    def _hextech_prior(self, offer: Mapping[str, Any], state: Mapping[str, Any]) -> float:
        try:
            return _finite(self._prior_policy._score_hextech_offer(offer, state), 0.0)
        except Exception:
            return 0.0

    def _sample_index(
        self, scores: Sequence[float], allow_temperature: bool = True
    ) -> tuple[int, bool]:
        n = len(scores)
        if n == 0:
            return 0, False
        clean = [_finite(score, 0.0) for score in scores]
        greedy = max(range(n), key=lambda idx: clean[idx])
        if n == 1:
            return 0, False
        if self.epsilon > 0.0 and self.rng.random() < self.epsilon:
            choice = self.rng.randrange(n)
            return choice, choice != greedy
        if not allow_temperature or self.temperature <= 1e-9:
            return greedy, False
        max_score = max(clean)
        weights = [
            math.exp(max(-60.0, min(60.0, (score - max_score) / self.temperature)))
            for score in clean
        ]
        total = sum(weights)
        if total <= 0.0 or not math.isfinite(total):
            return greedy, False
        r = self.rng.random() * total
        acc = 0.0
        chosen = n - 1
        for idx, weight in enumerate(weights):
            acc += weight
            if r <= acc:
                chosen = idx
                break
        return chosen, chosen != greedy

    @staticmethod
    def _offer_index(offer: Mapping[str, Any], position: int) -> int:
        raw = offer.get("index", position)
        try:
            return int(raw)
        except (TypeError, ValueError):
            return position

    # ------------------------------------------------------------------
    # Decisions
    # ------------------------------------------------------------------
    def _hextech_pool(
        self,
        tier: str,
        build_state: Mapping[str, Any],
        shown_ids: set[str],
        limit: int,
    ) -> list[dict[str, Any]]:
        held: set[str] = set()
        hextech = build_state.get("hextech")
        if isinstance(hextech, list):
            for entry in hextech:
                if isinstance(entry, Mapping):
                    held_id = str(entry.get("id", "") or "")
                elif isinstance(entry, str):
                    held_id = entry
                else:
                    continue
                if held_id:
                    held.add(held_id)
        pool: list[dict[str, Any]] = []
        for entry in self.catalog.augments:
            aug_id = str(entry.get("id", "") or "")
            if not aug_id or aug_id in held or aug_id in shown_ids:
                continue
            if aug_id in AVOID_HEXTECH_IDS:
                continue
            entry_tier = str(entry.get("tier", "") or "").strip().lower()
            if entry_tier != tier:
                entry_tier = self._prior_policy._augment_tier(entry)
            if entry_tier != tier:
                continue
            pool.append(entry)
            if len(pool) >= limit:
                break
        return pool

    def decide_hextech(self, req: Mapping[str, Any]) -> dict[str, Any]:
        offers_raw = req.get("offers")
        offers = [
            raw for raw in (offers_raw if isinstance(offers_raw, list) else [])
            if isinstance(raw, Mapping)
        ]
        build_state = req.get("build_state")
        if not isinstance(build_state, Mapping):
            build_state = {}
        rerolls_left = max(0, int(_finite(req.get("rerolls_left", 0), 0)))

        parsed: list[dict[str, Any]] = []
        for pos, offer in enumerate(offers):
            parsed.append(
                {
                    "index": self._offer_index(offer, pos),
                    "id": str(offer.get("id", "") or ""),
                    "offer": offer,
                    "tier": self._prior_policy._augment_tier(offer),
                    "can_pick": _as_bool(offer.get("can_pick", True)),
                    "can_reroll": _as_bool(offer.get("can_reroll", False)),
                    "prior": self._hextech_prior(offer, build_state),
                }
            )

        if not parsed:
            return {
                "action": "pick",
                "index": -1,
                "explore": False,
                "score": 0.0,
                "expected_reroll_gain": 0.0,
            }

        pickable = [item for item in parsed if item["can_pick"]]
        rerollable = [item for item in parsed if item["can_reroll"]]
        safe_pickable = [
            item for item in pickable if item["id"] not in AVOID_HEXTECH_IDS
        ]
        pick_candidates = safe_pickable if safe_pickable else pickable

        # Blocked rerollable cards are rerolled immediately for free.
        blocked_rerollable = [item for item in rerollable if not item["can_pick"]]
        if rerolls_left > 0 and blocked_rerollable:
            weakest_blocked = min(blocked_rerollable, key=lambda item: item["prior"])
            return {
                "action": "reroll",
                "index": int(weakest_blocked["index"]),
                "explore": False,
                "score": float(weakest_blocked["prior"]),
                "expected_reroll_gain": 0.0,
            }

        # All-pickable offers are avoided: try to escape by rerolling.
        if rerolls_left > 0 and not safe_pickable and rerollable:
            avoid_rerollable = [
                item for item in rerollable if item["id"] in AVOID_HEXTECH_IDS
            ]
            escape_pool = avoid_rerollable if avoid_rerollable else rerollable
            weakest_avoid = min(escape_pool, key=lambda item: item["prior"])
            return {
                "action": "reroll",
                "index": int(weakest_avoid["index"]),
                "explore": False,
                "score": float(weakest_avoid["prior"]),
                "expected_reroll_gain": 0.0,
            }

        if rerolls_left <= 0 or not rerollable:
            if not pick_candidates:
                return {
                    "action": "pick",
                    "index": -1,
                    "explore": False,
                    "score": 0.0,
                    "expected_reroll_gain": 0.0,
                }
            ranked_only = [
                (item, item["prior"], item["prior"]) for item in pick_candidates
            ]
            scores = [entry[1] for entry in ranked_only]
            choice_pos, explored = self._sample_index(scores)
            chosen_item, chosen_score, _ = ranked_only[choice_pos]
            return {
                "action": "pick",
                "index": int(chosen_item["index"]),
                "explore": bool(explored),
                "score": float(chosen_score),
                "expected_reroll_gain": 0.0,
            }

        tier = str(req.get("tier", "") or "").strip().lower()
        if tier not in {"silver", "gold", "prismatic"}:
            tier = parsed[0]["tier"]
        shown_ids = {str(item["offer"].get("id", "") or "") for item in parsed}
        pool_entries = self._hextech_pool(tier, build_state, shown_ids, 16)
        pool_priors = [self._hextech_prior(entry, build_state) for entry in pool_entries]

        # One forward pass over build_state + all safe pickable offers + pool samples.
        states: list[Mapping[str, Any]] = [build_state]
        for item in pick_candidates:
            aug_id = str(item["offer"].get("id", "") or "")
            states.append(apply_hypothetical_hextech(build_state, aug_id))
        for entry in pool_entries:
            aug_id = str(entry.get("id", "") or "")
            states.append(apply_hypothetical_hextech(build_state, aug_id))

        values = self._scan_states(states).detach().cpu().numpy().reshape(-1).tolist()
        n_pick = len(pick_candidates)
        pick_model_values = [float(values[1 + i]) for i in range(n_pick)]
        pool_model_values = [float(values[1 + n_pick + i]) for i in range(len(pool_entries))]

        # Normalize priors jointly over current offers + same-tier pool samples.
        joint_priors = [item["prior"] for item in parsed] + pool_priors
        norm_joint = self._normalize_prior(joint_priors)
        offer_norm_by_index: dict[int, float] = {}
        cursor = 0
        for item in parsed:
            offer_norm_by_index[item["index"]] = norm_joint[cursor]
            cursor += 1
        pool_norm = norm_joint[cursor:]

        blended_by_index: dict[int, float] = {}
        ranked: list[tuple[dict[str, Any], float, float]] = []
        for pos, item in enumerate(pick_candidates):
            model_val = pick_model_values[pos]
            blended = float(model_val + self.prior_blend * offer_norm_by_index.get(item["index"], 0.0))
            blended_by_index[item["index"]] = blended
            ranked.append((item, blended, model_val))

        pool_blended = [
            float(model_val + self.prior_blend * norm_prior)
            for model_val, norm_prior in zip(pool_model_values, pool_norm)
        ]

        if ranked:
            best_item, best_blended, _ = max(ranked, key=lambda entry: entry[1])
            v_max = best_blended
        else:
            best_item = None
            best_blended = float("-inf")
            v_max = float("-inf")

        if pool_blended and math.isfinite(v_max):
            expected_gain = float(
                sum(max(pool_val - v_max, 0.0) for pool_val in pool_blended) / len(pool_blended)
            )
        elif not pool_blended:
            expected_gain = 0.0
        else:
            expected_gain = 1.0

        tier_key = tier
        if rerolls_left >= 6:
            c_save = 0.03 if tier_key == "prismatic" else 0.05
        elif rerolls_left >= 3:
            c_save = 0.06 if tier_key == "prismatic" else 0.09
        else:
            c_save = 0.10 if tier_key == "prismatic" else 0.14

        threshold = c_save
        if rerolls_left >= 6 and pool_blended and math.isfinite(v_max):
            pool_p65 = float(np.quantile(np.asarray(pool_blended, dtype=np.float64), 0.65))
            if v_max < pool_p65:
                threshold = c_save * 0.5

        should_reroll = (not pick_candidates) or (expected_gain > threshold)
        if should_reroll:
            best_index = int(best_item["index"]) if best_item is not None else None
            priority = [
                item
                for item in rerollable
                if (not item["can_pick"]) or item["id"] in AVOID_HEXTECH_IDS
            ]
            candidates = priority if priority else list(rerollable)
            if best_index is not None and len(candidates) > 1:
                without_best = [
                    item for item in candidates if item["index"] != best_index
                ]
                if without_best:
                    candidates = without_best
            if candidates:
                weakest = min(
                    candidates,
                    key=lambda item: float(
                        blended_by_index.get(item["index"], item["prior"])
                    ),
                )
                return {
                    "action": "reroll",
                    "index": int(weakest["index"]),
                    "explore": False,
                    "score": float(best_blended if math.isfinite(best_blended) else 0.0),
                    "expected_reroll_gain": float(expected_gain),
                }

        if not ranked or best_item is None:
            if rerollable:
                weakest = min(
                    rerollable,
                    key=lambda item: float(blended_by_index.get(item["index"], item["prior"])),
                )
                return {
                    "action": "reroll",
                    "index": int(weakest["index"]),
                    "explore": False,
                    "score": 0.0,
                    "expected_reroll_gain": float(expected_gain),
                }
            return {
                "action": "pick",
                "index": -1,
                "explore": False,
                "score": 0.0,
                "expected_reroll_gain": float(expected_gain),
            }

        scores = [entry[1] for entry in ranked]
        choice_pos, explored = self._sample_index(scores)
        chosen_item, chosen_score, _ = ranked[choice_pos]
        return {
            "action": "pick",
            "index": int(chosen_item["index"]),
            "explore": bool(explored),
            "score": float(chosen_score),
            "expected_reroll_gain": float(expected_gain),
        }

    def decide_shop(self, req: Mapping[str, Any]) -> dict[str, Any]:
        offers_raw = req.get("offers")
        offers = [
            raw for raw in (offers_raw if isinstance(offers_raw, list) else [])
            if isinstance(raw, Mapping)
        ]
        build_state = req.get("build_state")
        if not isinstance(build_state, Mapping):
            build_state = {}
        gold = max(0.0, _finite(build_state.get("gold", 0.0), 0.0))
        can_reroll = _as_bool(req.get("can_reroll", False))
        reroll_price = max(0.0, _finite(req.get("reroll_price", 0.0), 0.0))
        reroll_affordable = can_reroll and gold + 1e-9 >= reroll_price
        min_buy = _finite(req.get("min_buy", 2.0), 2.0)
        reroll_keep = max(0.0, _finite(req.get("reroll_keep", 5.0), 5.0))
        max_rerolls = max(1, int(_finite(req.get("max_rerolls", 15), 15)))
        rerolls_used = max(0, int(_finite(req.get("rerolls_used", 0), 0)))
        ctx = self._prior_policy._build_context(build_state)
        blend = max(self.prior_blend, 0.25)

        parsed: list[dict[str, Any]] = []
        for pos, offer in enumerate(offers):
            price = max(0.0, _finite(offer.get("price", 0.0), 0.0))
            parsed.append(
                {
                    "index": self._offer_index(offer, pos),
                    "offer": offer,
                    "price": price,
                    "can_buy": _as_bool(offer.get("can_buy", False)),
                    "locked": _as_bool(offer.get("locked", False)),
                    "kind": str(offer.get("kind", "") or "").lower(),
                    "advisor": _finite(offer.get("advisor_score", 0.0), 0.0),
                    "would_combine": _as_bool(offer.get("would_combine", False)),
                }
            )
        if not parsed:
            return {"action": "go", "index": -1, "explore": False, "score": 0.0}

        buyables = [
            item
            for item in parsed
            if item["can_buy"] and gold + 1e-9 >= item["price"]
        ]
        lockables = [
            item
            for item in parsed
            if (not item["can_buy"])
            and (not item["locked"])
            and item["kind"] == "weapon"
            and (
                item["advisor"] >= 28.0
                or (item["would_combine"] and item["advisor"] >= 0.0)
            )
            and item["price"] <= gold + 70.0
        ]

        states: list[Mapping[str, Any]] = [build_state]
        for item in buyables:
            states.append(apply_hypothetical_shop_offer(build_state, item["offer"]))
        for item in lockables:
            hypothetical = dict(item["offer"])
            hypothetical["price"] = 0.0
            states.append(apply_hypothetical_shop_offer(build_state, hypothetical))

        values = self._scan_states(states).detach().cpu().numpy().reshape(-1).tolist()
        baseline = float(values[0]) if values else 0.0
        buy_deltas = [float(values[1 + i]) - baseline for i in range(len(buyables))]
        lock_offset = 1 + len(buyables)
        lock_deltas = [float(values[lock_offset + i]) - baseline - 0.08 for i in range(len(lockables))]

        eligible_buys: list[tuple[dict[str, Any], float]] = []
        for i, item in enumerate(buyables):
            offer = item["offer"]
            advisor = item["advisor"]
            kind = item["kind"]
            would_combine = item["would_combine"]
            synergy = self._prior_policy._offer_synergy(offer, ctx)
            pasha_raw = advisor + synergy
            if item["locked"] and advisor >= 0.0:
                prior_term = 1.5 + 0.5 * math.tanh(max(0.0, pasha_raw) / 15.0)
            elif kind == "weapon" and advisor < 0.0:
                prior_term = -1.2
            elif would_combine and advisor >= 0.0:
                prior_term = 1.1 + 0.3 * math.tanh(pasha_raw / 30.0)
            elif pasha_raw >= min_buy:
                prior_term = 0.25 + 0.75 * math.tanh(pasha_raw / 15.0)
            else:
                prior_term = 0.15 * math.tanh(pasha_raw / 10.0) - 0.15
            neural_delta = float(buy_deltas[i])
            buy_score = neural_delta + blend * prior_term
            eligible = buy_score > 0.0 and not (
                kind == "weapon" and advisor < 0.0 and neural_delta < 1.0
            )
            if eligible:
                eligible_buys.append((item, float(buy_score)))

        eligible_locks: list[tuple[dict[str, Any], float]] = []
        for i, item in enumerate(lockables):
            advisor = item["advisor"]
            neural_delta = float(lock_deltas[i])
            lock_score = neural_delta + blend * (
                0.45 + 0.35 * math.tanh(advisor / 40.0)
            )
            if lock_score > 0.0:
                eligible_locks.append((item, float(lock_score)))

        reroll_ok = (
            reroll_affordable
            and rerolls_used < max_rerolls
            and (
                reroll_price <= 0.0
                or (
                    gold - reroll_price >= max(reroll_keep, 10.0)
                    and reroll_price <= 0.45 * gold
                )
            )
        )
        reroll_score = float(-0.5 * reroll_price / max(gold, 1.0))

        candidates: list[dict[str, Any]] = [
            {"action": "go", "index": -1, "score": 0.0}
        ]
        for item, score in eligible_buys:
            candidates.append(
                {"action": "buy", "index": int(item["index"]), "score": score}
            )
        for item, score in eligible_locks:
            candidates.append(
                {"action": "lock", "index": int(item["index"]), "score": score}
            )
        if reroll_ok:
            candidates.append(
                {"action": "reroll", "index": -1, "score": reroll_score}
            )

        if eligible_buys:
            best_item, best_score = max(eligible_buys, key=lambda entry: entry[1])
            choice = {
                "action": "buy",
                "index": int(best_item["index"]),
                "score": float(best_score),
            }
        elif eligible_locks:
            best_item, best_score = max(eligible_locks, key=lambda entry: entry[1])
            choice = {
                "action": "lock",
                "index": int(best_item["index"]),
                "score": float(best_score),
            }
        elif reroll_ok:
            choice = {"action": "reroll", "index": -1, "score": reroll_score}
        else:
            choice = {"action": "go", "index": -1, "score": 0.0}

        explored = False
        if self.epsilon > 0.0 and self.rng.random() < self.epsilon:
            alternative = self.rng.choice(candidates)
            explored = (
                alternative["action"] != choice["action"]
                or alternative["index"] != choice["index"]
            )
            choice = alternative

        return {
            "action": str(choice["action"]),
            "index": int(choice["index"]),
            "explore": bool(explored),
            "score": float(choice["score"]) if math.isfinite(float(choice["score"])) else 0.0,
        }

    def decide_upgrade(self, req: Mapping[str, Any]) -> dict[str, Any]:
        offers_raw = req.get("offers")
        offers = [
            raw for raw in (offers_raw if isinstance(offers_raw, list) else [])
            if isinstance(raw, Mapping)
        ]
        build_state = req.get("build_state")
        if not isinstance(build_state, Mapping):
            build_state = {}
        gold = max(0.0, _finite(build_state.get("gold", 0.0), 0.0))
        can_reroll = _as_bool(req.get("can_reroll", False))
        reroll_price = max(0.0, _finite(req.get("reroll_price", 0.0), 0.0))
        reroll_allowed = can_reroll and gold + 1e-9 >= reroll_price

        parsed: list[dict[str, Any]] = []
        for pos, offer in enumerate(offers):
            if not _as_bool(offer.get("can_pick", True)):
                continue
            parsed.append(
                {
                    "index": self._offer_index(offer, pos),
                    "offer": offer,
                }
            )

        if not parsed:
            if reroll_allowed:
                return {"action": "reroll", "index": -1, "explore": False, "score": 0.0}
            return {"action": "pick", "index": -1, "explore": False, "score": 0.0}

        states: list[Mapping[str, Any]] = [build_state]
        for item in parsed:
            states.append(
                apply_effects_to_state(build_state, item["offer"].get("effects"))
            )
        values = self._scan_states(states).detach().cpu().numpy().reshape(-1).tolist()
        baseline = float(values[0]) if values else 0.0
        deltas = [float(values[1 + i]) - baseline for i in range(len(parsed))]
        ctx = self._prior_policy._build_context(build_state)
        blend = max(self.prior_blend, 0.25)
        pasha_raws: list[float] = []
        blended: list[float] = []
        for i, item in enumerate(parsed):
            offer = item["offer"]
            advisor = _finite(offer.get("advisor_score", 0.0), 0.0)
            synergy = self._prior_policy._offer_synergy(offer, ctx)
            pasha_raw = advisor + synergy
            pasha_raws.append(pasha_raw)
            blended.append(deltas[i] + blend * math.tanh(pasha_raw / 10.0))
        best_pasha_raw = max(pasha_raws)
        best_delta = max(deltas)

        should_reroll = reroll_allowed and (
            (reroll_price <= 0.0 and best_pasha_raw < 4.0)
            or (
                best_pasha_raw <= 0.5
                and best_delta <= 0.0
                and gold - reroll_price >= 25.0
                and reroll_price <= max(10.0, 0.20 * gold)
            )
        )
        if should_reroll:
            return {
                "action": "reroll",
                "index": -1,
                "explore": False,
                "score": float(best_delta),
            }

        choice_pos, explored = self._sample_index(blended)
        chosen = parsed[choice_pos]
        return {
            "action": "pick",
            "index": int(chosen["index"]),
            "explore": bool(explored),
            "score": float(blended[choice_pos]),
        }

    def decide_crate(self, req: Mapping[str, Any]) -> dict[str, Any]:
        item = req.get("item") if isinstance(req.get("item"), Mapping) else {}
        build_state = req.get("build_state")
        if not isinstance(build_state, Mapping):
            build_state = {}

        take_offer = dict(item)
        take_offer["price"] = 0.0
        if not take_offer.get("kind"):
            take_offer["kind"] = "item"
        take_state = apply_hypothetical_shop_offer(build_state, take_offer)

        recycle_state = _deepcopy_state(build_state)
        recycle_gold = max(0.0, _finite(item.get("recycle_gold", 0.0), 0.0))
        old_gold = recycle_state.get("gold", 0)
        new_gold = max(0.0, _finite(old_gold, 0.0) + recycle_gold)
        if isinstance(old_gold, int) and not isinstance(old_gold, bool) and float(new_gold).is_integer():
            recycle_state["gold"] = int(new_gold)
        else:
            recycle_state["gold"] = float(new_gold)

        values = self._scan_states([take_state, recycle_state]).detach().cpu().numpy().reshape(-1).tolist()
        raw_take_score = float(values[0]) if values else 0.0
        recycle_score = float(values[1]) if len(values) > 1 else 0.0
        advisor = _finite(item.get("advisor_score", 0.0), 0.0)
        kind = str(item.get("kind", "item") or "item").lower()
        blend = max(self.prior_blend, 0.25)
        if kind == "weapon" and advisor < 0.0:
            take_prior = -1.2
        else:
            take_prior = 0.25 * math.tanh(max(0.0, advisor) / 10.0) + 0.08
        take_score = raw_take_score + blend * take_prior
        action = "take" if take_score >= recycle_score else "recycle"
        explored = False
        if self.epsilon > 0.0 and self.rng.random() < self.epsilon:
            sampled = "take" if self.rng.random() < 0.5 else "recycle"
            explored = sampled != action
            action = sampled
        return {
            "action": action,
            "explore": bool(explored),
            "score": float(take_score if action == "take" else recycle_score),
        }

    def decide_menu(self, req: Mapping[str, Any]) -> dict[str, Any]:
        kind = str(req.get("kind", "") or "").strip().lower()
        options_raw = req.get("options")
        options = [
            (pos, raw)
            for pos, raw in enumerate(options_raw if isinstance(options_raw, list) else [])
            if isinstance(raw, Mapping)
        ]
        if not options:
            return {"action": "pick", "index": -1}

        if kind == "character":
            available = [
                (self._offer_index(raw, pos), str(raw.get("id", "") or ""))
                for pos, raw in options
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
            char_id = str(req.get("character_id", "") or "")

            def _matches_pref(raw: Mapping[str, Any], pref: str) -> bool:
                opt_id = str(raw.get("id", "") or "").lower()
                return opt_id == pref or opt_id.startswith(pref + "_") or opt_id.startswith(pref)

            for pref in CHAR_WEAPON_PREFS.get(char_id, ()):
                for pos, raw in options:
                    advisor = _finite(raw.get("advisor_score", 0.0), 0.0)
                    if advisor < 0.0:
                        continue
                    if _matches_pref(raw, pref):
                        return {"action": "pick", "index": int(self._offer_index(raw, pos))}
            best_pos: int | None = None
            best_advisor = 0.0
            for pos, raw in options:
                advisor = _finite(raw.get("advisor_score", 0.0), 0.0)
                if advisor > best_advisor:
                    best_advisor = advisor
                    best_pos = pos
            if best_pos is not None:
                pos, raw = options[best_pos]
                return {"action": "pick", "index": int(self._offer_index(raw, pos))}
            for pref in DEFAULT_WEAPON_PREFS:
                for pos, raw in options:
                    if _matches_pref(raw, pref):
                        return {"action": "pick", "index": int(self._offer_index(raw, pos))}
            pos, raw = options[0]
            return {"action": "pick", "index": int(self._offer_index(raw, pos))}

        if kind == "difficulty":
            scored: list[tuple[int, int]] = []
            for pos, raw in options:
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
                        try:
                            danger_val = int(match.group(1))
                        except ValueError:
                            danger_val = None
                if danger_val is not None:
                    scored.append((danger_val, idx))
            if scored:
                exact = [idx for danger, idx in scored if danger == self.target_danger]
                if exact:
                    return {"action": "pick", "index": int(exact[0])}
                below = [(danger, idx) for danger, idx in scored if danger <= self.target_danger]
                if below:
                    below.sort(key=lambda pair: (pair[0], -pair[1]))
                    return {"action": "pick", "index": int(below[-1][1])}
                scored.sort(key=lambda pair: (pair[0], pair[1]))
                return {"action": "pick", "index": int(scored[0][1])}
            pos, raw = options[0]
            return {"action": "pick", "index": int(self._offer_index(raw, pos))}

        pos, raw = options[0]
        return {"action": "pick", "index": int(self._offer_index(raw, pos))}


__all__ = ["NeuralAfterstatePolicy"]

"""Pure reward-driven RL policy (weaned: zero Pasha action heuristics)."""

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
from ..dataset import apply_effects_to_state
from ..features import (
    apply_hypothetical_hextech,
    apply_hypothetical_shop_offer,
    apply_hypothetical_starting_weapon,
    encode_build_state,
    stack_encoded,
)
from ..models.rl_agent_net import BuildRLNet
from ..rl_dataset import extract_lock_feats, extract_meta_feats
from .collector_policy import AVOID_HEXTECH_IDS, DEFAULT_TARGET_CHARS

INT_FEATURE_KEYS = {"char_idx", "hextech_ids"}
TIER_BONUS_KEYS = ("silver", "gold", "prismatic")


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


class PureRLPolicy:
    """Policy that derives every decision purely from ``BuildRLNet`` outputs."""

    def __init__(
        self,
        catalog: HextechCatalog | None,
        checkpoint_path: str | Path,
        *,
        device: str = "auto",
        temperature: float = 0.0,
        epsilon: float = 0.0,
        wean_alpha: float = 0.0,
        target_chars: Sequence[str] | None = None,
        target_danger: int = 6,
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
        self.wean_alpha = max(0.0, _finite(wean_alpha, 0.0))
        self.target_chars = (
            [str(c) for c in target_chars] if target_chars else list(DEFAULT_TARGET_CHARS)
        )
        self.target_danger = int(target_danger)
        self.rng = random.Random()

        checkpoint = torch.load(
            self.checkpoint_path, map_location="cpu", weights_only=False
        )
        if not isinstance(checkpoint, Mapping):
            raise ValueError(f"Invalid RL checkpoint at {self.checkpoint_path}")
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
        }
        kwargs = {key: saved_kwargs[key] for key in allowed if key in saved_kwargs}
        if "feat_dim" not in kwargs:
            kwargs["feat_dim"] = int(self.catalog.feat_dim)

        self.model = BuildRLNet(num_augments=num_augments, **kwargs)
        state_dict = checkpoint.get("model_state_dict", checkpoint)
        if not isinstance(state_dict, Mapping):
            raise ValueError(f"Checkpoint at {self.checkpoint_path} has no model_state_dict")
        self.model.load_state_dict(state_dict)
        self.model.to(self.device)
        self.model.eval()

        self._char_cycle = 0
        self._char_lock = threading.Lock()

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _offer_index(offer: Mapping[str, Any], position: int) -> int:
        raw = offer.get("index", position)
        try:
            return int(raw)
        except (TypeError, ValueError):
            return position

    def _augment_tier(self, offer: Mapping[str, Any]) -> str:
        tier = str(offer.get("tier", "") or "").strip().lower()
        if tier in TIER_BONUS_KEYS:
            return tier
        aug_id = str(offer.get("id", "") or "")
        for candidate in TIER_BONUS_KEYS:
            if aug_id.lower().startswith(f"{candidate}_"):
                return candidate
        try:
            entry = self.catalog.get_entry(aug_id)
            tier = str(entry.get("tier", "") or "").strip().lower()
            if tier in TIER_BONUS_KEYS:
                return tier
        except (KeyError, AttributeError, TypeError):
            pass
        return "gold"

    def _sample_index(self, scores: Sequence[float]) -> tuple[int, bool]:
        n = len(scores)
        if n == 0:
            return 0, False
        clean = [_finite(score, 0.0) for score in scores]
        greedy = max(range(n), key=lambda i: clean[i])
        if n == 1:
            return 0, False
        if self.epsilon > 0.0 and self.rng.random() < self.epsilon:
            choice = self.rng.randrange(n)
            return choice, choice != greedy
        if self.temperature <= 1e-9:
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

    def _forward_states(self, states: Sequence[Mapping[str, Any]]) -> dict[str, torch.Tensor]:
        state_list = list(states)
        if not state_list:
            device = self.device
            return {
                "state_h": torch.zeros((0, self.model.d_model), device=device),
                "q_min": torch.zeros((0,), device=device),
            }
        encoded = [encode_build_state(state, self.catalog) for state in state_list]
        stacked = stack_encoded(encoded)
        batch: dict[str, torch.Tensor] = {}
        for name, array in stacked.items():
            tensor = torch.from_numpy(np.ascontiguousarray(array))
            if name in INT_FEATURE_KEYS:
                tensor = tensor.to(device=self.device, dtype=torch.long)
            else:
                tensor = tensor.to(device=self.device, dtype=torch.float32)
            batch[name] = tensor
        with torch.no_grad():
            outputs = self.model(batch)
        return outputs

    def _scan_q(self, states: Sequence[Mapping[str, Any]]) -> list[float]:
        outputs = self._forward_states(states)
        return np.asarray(
            outputs["q_min"].detach().cpu().numpy(), dtype=np.float64
        ).reshape(-1).tolist()

    def _meta_feats_tensor(
        self, req: Mapping[str, Any], state: Mapping[str, Any]
    ) -> torch.Tensor:
        feats = extract_meta_feats(req, state)
        return torch.from_numpy(feats.reshape(1, -1)).to(
            device=self.device, dtype=torch.float32
        )

    def _hextech_pool(
        self,
        tier: str,
        build_state: Mapping[str, Any],
        shown_ids: set[str],
        limit: int = 16,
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
            if self._augment_tier(entry) != tier:
                continue
            pool.append(entry)
            if len(pool) >= limit:
                break
        return pool

    # ------------------------------------------------------------------
    # Decisions
    # ------------------------------------------------------------------
    def decide_hextech(self, req: Mapping[str, Any]) -> dict[str, Any]:
        offers_raw = req.get("offers")
        offers = [
            (pos, raw)
            for pos, raw in enumerate(offers_raw if isinstance(offers_raw, list) else [])
            if isinstance(raw, Mapping)
        ]
        build_state = req.get("build_state")
        if not isinstance(build_state, Mapping):
            build_state = {}
        rerolls_left = max(0, int(_finite(req.get("rerolls_left", 0), 0)))

        if not offers:
            return {
                "action": "pick",
                "index": -1,
                "explore": False,
                "score": 0.0,
                "expected_reroll_gain": 0.0,
            }

        parsed: list[dict[str, Any]] = []
        for pos, raw in offers:
            aug_id = str(raw.get("id", "") or "")
            parsed.append(
                {
                    "index": self._offer_index(raw, pos),
                    "id": aug_id,
                    "offer": raw,
                    "tier": self._augment_tier(raw),
                    "can_pick": _as_bool(raw.get("can_pick", True)),
                    "can_reroll": _as_bool(raw.get("can_reroll", False)),
                }
            )

        pickable = [item for item in parsed if item["can_pick"]]
        rerollable = [item for item in parsed if item["can_reroll"]]
        safe_pickable = [
            item for item in pickable if item["id"] not in AVOID_HEXTECH_IDS
        ]
        blocked_rerollable = [
            item for item in rerollable if not item["can_pick"]
        ]

        tier = str(req.get("tier", "") or "").strip().lower()
        if tier not in TIER_BONUS_KEYS:
            tier = parsed[0]["tier"]
        shown_ids = {item["id"] for item in parsed}
        pool_entries = self._hextech_pool(tier, build_state, shown_ids, 16)

        states: list[Mapping[str, Any]] = [build_state]
        for item in parsed:
            states.append(apply_hypothetical_hextech(build_state, item["id"]))
        for entry in pool_entries:
            aug_id = str(entry.get("id", "") or "")
            states.append(apply_hypothetical_hextech(build_state, aug_id))

        outputs = self._forward_states(states)
        state_h = outputs["state_h"]
        q_all = np.asarray(
            outputs["q_min"].detach().cpu().numpy(), dtype=np.float64
        ).reshape(-1).tolist()
        offer_scores = [float(q_all[1 + i]) for i in range(len(parsed))]
        pool_scores = [
            float(q_all[1 + len(parsed) + i]) for i in range(len(pool_entries))
        ]
        score_by_index = {
            item["index"]: offer_scores[i] for i, item in enumerate(parsed)
        }

        # Free-reroll blocked cards first.
        if rerolls_left > 0 and blocked_rerollable:
            weakest = min(
                blocked_rerollable,
                key=lambda item: score_by_index.get(item["index"], 0.0),
            )
            return {
                "action": "reroll",
                "index": int(weakest["index"]),
                "explore": False,
                "score": float(score_by_index.get(weakest["index"], 0.0)),
                "expected_reroll_gain": 0.0,
            }

        # All pickable offers are avoided: escape immediately if rerolls remain.
        if rerolls_left > 0 and not safe_pickable and rerollable:
            escape = [
                item for item in rerollable if item["id"] in AVOID_HEXTECH_IDS
            ] or rerollable
            weakest = min(
                escape, key=lambda item: score_by_index.get(item["index"], 0.0)
            )
            return {
                "action": "reroll",
                "index": int(weakest["index"]),
                "explore": False,
                "score": float(score_by_index.get(weakest["index"], 0.0)),
                "expected_reroll_gain": 0.0,
            }

        if rerolls_left <= 0 or not rerollable:
            if not safe_pickable:
                return {
                    "action": "pick",
                    "index": -1,
                    "explore": False,
                    "score": 0.0,
                    "expected_reroll_gain": 0.0,
                }
            scores = [score_by_index[item["index"]] for item in safe_pickable]
            choice_pos, explored = self._sample_index(scores)
            chosen = safe_pickable[choice_pos]
            return {
                "action": "pick",
                "index": int(chosen["index"]),
                "explore": bool(explored),
                "score": float(scores[choice_pos]),
                "expected_reroll_gain": 0.0,
            }

        # Compare expected reroll gain vs learned hextech_reroll_bonus.
        meta_q = self.model.score_meta_action(
            state_h[0:1], self._meta_feats_tensor(req, build_state)
        )
        bonus = float(meta_q[0, 3].detach().cpu().item())
        safe_ranked = [
            (item, score_by_index[item["index"]]) for item in safe_pickable
        ]
        ranked_scores = [score for _, score in safe_ranked]
        choice_pos, explored = self._sample_index(ranked_scores)
        best_item, best_q = max(safe_ranked, key=lambda pair: pair[1])
        if pool_scores:
            expected_gain = float(
                sum(max(pool_q - best_q, 0.0) for pool_q in pool_scores)
                / len(pool_scores)
            )
        else:
            expected_gain = 0.0
        should_reroll = expected_gain > bonus
        if should_reroll:
            candidates = list(rerollable)
            best_index = int(best_item["index"])
            if len(candidates) > 1:
                without_best = [
                    item for item in candidates if item["index"] != best_index
                ]
                if without_best:
                    candidates = without_best
            weakest = min(
                candidates,
                key=lambda item: score_by_index.get(item["index"], 0.0),
            )
            return {
                "action": "reroll",
                "index": int(weakest["index"]),
                "explore": False,
                "score": float(best_q),
                "expected_reroll_gain": float(expected_gain),
            }

        # Best-offer pick (sampled according to _sample_index).
        if best_item["index"] != safe_ranked[choice_pos][0]["index"] and self.temperature <= 1e-9 and self.epsilon <= 0.0:
            choice_pos = next(
                i for i, (item, _) in enumerate(safe_ranked) if item["index"] == best_item["index"]
            )
        chosen_item, chosen_score = safe_ranked[choice_pos]
        return {
            "action": "pick",
            "index": int(chosen_item["index"]),
            "explore": bool(explored),
            "score": float(chosen_score),
            "expected_reroll_gain": float(expected_gain),
        }

    def decide_shop(self, req: Mapping[str, Any]) -> dict[str, Any]:
        offers_raw = req.get("offers")
        offers_raw_list = offers_raw if isinstance(offers_raw, list) else []
        build_state = req.get("build_state")
        if not isinstance(build_state, Mapping):
            build_state = {}
        gold = max(0.0, _finite(build_state.get("gold", 0.0), 0.0))

        parsed: list[dict[str, Any]] = []
        for pos, raw in enumerate(offers_raw_list):
            if not isinstance(raw, Mapping):
                continue
            price = max(0.0, _finite(raw.get("price", 0.0), 0.0))
            parsed.append(
                {
                    "index": self._offer_index(raw, pos),
                    "offer": raw,
                    "price": price,
                    "can_buy": _as_bool(raw.get("can_buy", False)),
                    "locked": _as_bool(raw.get("locked", False)),
                }
            )

        buyables = [
            item
            for item in parsed
            if item["can_buy"] and gold + 1e-9 >= item["price"]
        ]
        lockables = [
            item
            for item in parsed
            if (not item["can_buy"]) and (not item["locked"])
        ]

        states: list[Mapping[str, Any]] = [build_state]
        for item in buyables:
            states.append(apply_hypothetical_shop_offer(build_state, item["offer"]))
        for item in lockables:
            hypothetical = dict(item["offer"])
            hypothetical["price"] = 0.0
            states.append(apply_hypothetical_shop_offer(build_state, hypothetical))

        outputs = self._forward_states(states)
        q_all = outputs["q_min"].detach().cpu().numpy().reshape(-1).tolist()
        meta_q = self.model.score_meta_action(
            outputs["state_h"][0:1], self._meta_feats_tensor(req, build_state)
        )
        shop_reroll_q = float(meta_q[0, 0].detach().cpu().item())
        shop_go_q = float(meta_q[0, 1].detach().cpu().item())

        candidates: list[dict[str, Any]] = []
        cursor = 1
        for item in buyables:
            score = float(q_all[cursor])
            cursor += 1
            if self.wean_alpha > 0.0:
                score += self.wean_alpha * 0.01 * _finite(
                    item["offer"].get("advisor_score", 0.0), 0.0
                )
            candidates.append(
                {"action": "buy", "index": int(item["index"]), "score": score}
            )
        if lockables:
            h_base = outputs["state_h"][0:1]
            h_lock_items = outputs["state_h"][1 + len(buyables) :]
            lock_feats_batch = torch.from_numpy(
                np.stack(
                    [
                        extract_lock_feats(it["offer"], req, build_state)
                        for it in lockables
                    ],
                    axis=0,
                )
            ).to(device=self.device, dtype=torch.float32)
            with torch.no_grad():
                lock_q = (
                    self.model.score_lock_action(
                        h_base.expand(len(lockables), -1),
                        h_lock_items,
                        lock_feats_batch,
                    )
                    .detach()
                    .cpu()
                    .numpy()
                    .reshape(-1)
                    .tolist()
                )
            for j, item in enumerate(lockables):
                candidates.append(
                    {
                        "action": "lock",
                        "index": int(item["index"]),
                        "score": float(lock_q[j]),
                    }
                )

        can_reroll = _as_bool(req.get("can_reroll", False))
        reroll_price = max(0.0, _finite(req.get("reroll_price", 0.0), 0.0))
        if can_reroll and gold + 1e-9 >= reroll_price:
            candidates.append(
                {"action": "reroll", "index": -1, "score": shop_reroll_q}
            )
        candidates.append({"action": "go", "index": -1, "score": shop_go_q})

        scores = [candidate["score"] for candidate in candidates]
        choice_pos, explored = self._sample_index(scores)
        chosen = candidates[choice_pos]
        return {
            "action": str(chosen["action"]),
            "index": int(chosen["index"]),
            "explore": bool(explored),
            "score": float(chosen["score"]),
        }

    def decide_upgrade(self, req: Mapping[str, Any]) -> dict[str, Any]:
        offers_raw = req.get("offers")
        offers = [
            (pos, raw)
            for pos, raw in enumerate(offers_raw if isinstance(offers_raw, list) else [])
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
        for pos, raw in offers:
            if not _as_bool(raw.get("can_pick", True)):
                continue
            parsed.append(
                {"index": self._offer_index(raw, pos), "offer": raw}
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
        outputs = self._forward_states(states)
        q_all = outputs["q_min"].detach().cpu().numpy().reshape(-1).tolist()
        meta_q = self.model.score_meta_action(
            outputs["state_h"][0:1], self._meta_feats_tensor(req, build_state)
        )
        upgrade_reroll_q = float(meta_q[0, 2].detach().cpu().item())

        candidates: list[dict[str, Any]] = []
        for i, item in enumerate(parsed):
            score = float(q_all[1 + i])
            if self.wean_alpha > 0.0:
                score += self.wean_alpha * 0.01 * _finite(
                    item["offer"].get("advisor_score", 0.0), 0.0
                )
            candidates.append(
                {"action": "pick", "index": int(item["index"]), "score": score}
            )
        if reroll_allowed:
            candidates.append(
                {"action": "reroll", "index": -1, "score": upgrade_reroll_q}
            )

        scores = [candidate["score"] for candidate in candidates]
        choice_pos, explored = self._sample_index(scores)
        chosen = candidates[choice_pos]
        return {
            "action": str(chosen["action"]),
            "index": int(chosen["index"]),
            "explore": bool(explored),
            "score": float(chosen["score"]),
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

        recycle_state = copy.deepcopy(dict(build_state))
        recycle_gold = max(0.0, _finite(item.get("recycle_gold", 0.0), 0.0))
        old_gold = recycle_state.get("gold", 0)
        new_gold = max(0.0, _finite(old_gold, 0.0) + recycle_gold)
        if (
            isinstance(old_gold, int)
            and not isinstance(old_gold, bool)
            and float(new_gold).is_integer()
        ):
            recycle_state["gold"] = int(new_gold)
        else:
            recycle_state["gold"] = float(new_gold)

        outputs = self._forward_states([take_state, recycle_state])
        scores = outputs["q_min"].detach().cpu().numpy().reshape(-1).tolist()
        take_score = float(scores[0]) if len(scores) > 0 else 0.0
        recycle_score = float(scores[1]) if len(scores) > 1 else 0.0
        if self.wean_alpha > 0.0:
            take_score += self.wean_alpha * 0.01 * _finite(
                item.get("advisor_score", 0.0), 0.0
            )
        choice_pos, explored = self._sample_index([take_score, recycle_score])
        action = "take" if choice_pos == 0 else "recycle"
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
                            self._char_cycle = (
                                self._char_cycle + offset + 1
                            ) % max(1, len(targets))
                            return {"action": "pick", "index": int(idx)}
                idx, _ = available[self._char_cycle % len(available)]
                self._char_cycle = (self._char_cycle + 1) % max(1, len(targets))
                return {"action": "pick", "index": int(idx)}

        if kind == "weapon":
            char_id = str(req.get("character_id", "") or "")
            states = [
                apply_hypothetical_starting_weapon(
                    char_id, raw, self.target_danger
                )
                for _, raw in options
            ]
            outputs = self._forward_states(states)
            scores = outputs["q_min"].detach().cpu().numpy().reshape(-1).tolist()
            choice_pos, explored = self._sample_index(scores)
            pos, raw = options[choice_pos]
            return {
                "action": "pick",
                "index": int(self._offer_index(raw, pos)),
                "explore": bool(explored),
                "score": float(scores[choice_pos]),
            }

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
                below = [
                    (danger, idx) for danger, idx in scored if danger <= self.target_danger
                ]
                if below:
                    below.sort(key=lambda pair: (pair[0], -pair[1]))
                    return {"action": "pick", "index": int(below[-1][1])}
                scored.sort(key=lambda pair: (pair[0], pair[1]))
                return {"action": "pick", "index": int(scored[0][1])}
            pos, raw = options[0]
            return {"action": "pick", "index": int(self._offer_index(raw, pos))}

        pos, raw = options[0]
        return {"action": "pick", "index": int(self._offer_index(raw, pos))}


__all__ = ["PureRLPolicy"]

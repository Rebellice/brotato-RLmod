"""Pure reward-driven RL policy (weaned: zero Pasha action heuristics)."""

from __future__ import annotations

import copy
import math
import random
import re
import threading
import time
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
from .collector_policy import (
    AVOID_HEXTECH_IDS,
    DEFAULT_TARGET_CHARS,
    effective_avoid_hextech_ids,
)

INT_FEATURE_KEYS = {"char_idx", "hextech_ids", "item_mech_ids"}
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
        ucb_beta: float = 0.0,
        target_chars: Sequence[str] | None = None,
        target_danger: int = 6,
        allow_upgrade_reroll: bool = True,
        upgrade_reroll_pess_beta: float | None = None,
        shop_buy_order_lookahead: bool = False,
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
        self.ucb_beta = _finite(ucb_beta, 0.0)
        self.target_chars = (
            [str(c) for c in target_chars] if target_chars else list(DEFAULT_TARGET_CHARS)
        )
        self.target_danger = int(target_danger)
        self.allow_upgrade_reroll = bool(allow_upgrade_reroll)
        self.shop_buy_order_lookahead = bool(shop_buy_order_lookahead)
        self._explicit_upgrade_reroll_pess_beta = upgrade_reroll_pess_beta is not None
        self.upgrade_reroll_pess_beta = (
            max(0.0, _finite(upgrade_reroll_pess_beta, 1.5))
            if upgrade_reroll_pess_beta is not None
            else 1.5
        )
        self.rng = random.Random()
        self._model_lock = threading.RLock()

        models, info = self._load_models_from_checkpoint(self.checkpoint_path)
        self.models: list[BuildRLNet] = models
        self.model: BuildRLNet = models[0]
        self.ensemble_size: int = len(models)
        self.checkpoint_info: dict[str, Any] = info
        if not self._explicit_upgrade_reroll_pess_beta:
            self.upgrade_reroll_pess_beta = self._default_pess_beta_for_info(info)

        self._char_cycle = 0
        self._char_lock = threading.Lock()

    def _load_models_from_checkpoint(
        self, checkpoint_path: str | Path
    ) -> tuple[list[BuildRLNet], dict[str, Any]]:
        path_str = str(checkpoint_path)
        checkpoint: Any = None
        last_exc: Exception | None = None
        for _attempt in range(4):
            try:
                checkpoint = torch.load(path_str, map_location="cpu", weights_only=False)
                break
            except (PermissionError, EOFError, RuntimeError) as exc:
                last_exc = exc
                time.sleep(0.05)
        if checkpoint is None and last_exc is not None:
            raise last_exc
        if not isinstance(checkpoint, Mapping):
            raise ValueError(f"Invalid RL checkpoint at {path_str}")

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
            "meta_feat_dim",
            "num_mech_items",
            "num_mech_tokens",
        }
        kwargs = {key: saved_kwargs[key] for key in allowed if key in saved_kwargs}
        if "feat_dim" not in kwargs:
            kwargs["feat_dim"] = int(self.catalog.feat_dim)

        ens_list = checkpoint.get("ensemble_state_dicts")
        state_dicts: list[Mapping[str, Any]] = []
        if isinstance(ens_list, list):
            state_dicts = [sd for sd in ens_list if isinstance(sd, Mapping)]
        if not state_dicts:
            single = checkpoint.get("model_state_dict", checkpoint)
            if not isinstance(single, Mapping):
                raise ValueError(f"Checkpoint at {path_str} has no model_state_dict")
            state_dicts = [single]

        loaded: list[BuildRLNet] = []
        for state_dict in state_dicts:
            net_kwargs = dict(kwargs)
            if "meta_feat_dim" not in net_kwargs and isinstance(state_dict.get("meta_mlp.0.weight"), torch.Tensor):
                d_m = int(net_kwargs.get("d_model", 64))
                inferred = int(state_dict["meta_mlp.0.weight"].shape[1]) - d_m
                if inferred > 0:
                    net_kwargs["meta_feat_dim"] = inferred
            net = BuildRLNet(num_augments=num_augments, **net_kwargs)
            net.load_state_dict(state_dict)
            net.to(self.device)
            net.eval()
            loaded.append(net)

        dr_fit_info = checkpoint.get("dr_fit_info")
        if not isinstance(dr_fit_info, Mapping):
            dr_fit_info = {}
        info = {
            "ensemble_size": len(loaded),
            "d_model": int(loaded[0].d_model),
            "n_layers": int(kwargs.get("n_layers", 1)),
            "meta_feat_dim": int(loaded[0].meta_feat_dim),
            "upgrade_reroll_mode": str(checkpoint.get("upgrade_reroll_mode", "abs_q")),
            "dr_method": str(dr_fit_info.get("method", "dr")),
            "dr_recommended_pess_beta": dr_fit_info.get("recommended_pess_beta"),
            "val_loss": _finite(checkpoint.get("val_loss", 0.0), 0.0),
            "checkpoint": path_str,
        }
        return loaded, info

    @staticmethod
    def _default_pess_beta_for_info(info: Mapping[str, Any]) -> float:
        rec = info.get("dr_recommended_pess_beta")
        if rec is not None:
            return max(0.0, _finite(rec, 0.0))
        if str(info.get("dr_method", "")) == "local_bellman":
            return 0.0
        return 1.5

    def reload_checkpoint(
        self,
        checkpoint_path: str | Path,
        *,
        temperature: float | None = None,
        epsilon: float | None = None,
        ucb_beta: float | None = None,
    ) -> dict[str, Any]:
        """Thread-safely load new ensemble/model weights without blocking live actors."""
        new_models, info = self._load_models_from_checkpoint(checkpoint_path)
        with self._model_lock:
            self.models = new_models
            self.model = new_models[0]
            self.ensemble_size = len(new_models)
            self.checkpoint_path = str(checkpoint_path)
            self.checkpoint_info = dict(info)
            if not self._explicit_upgrade_reroll_pess_beta:
                self.upgrade_reroll_pess_beta = self._default_pess_beta_for_info(info)
            if temperature is not None:
                self.temperature = max(0.0, _finite(temperature, self.temperature))
            if epsilon is not None:
                self.epsilon = max(0.0, min(1.0, _finite(epsilon, self.epsilon)))
            if ucb_beta is not None:
                self.ucb_beta = _finite(ucb_beta, self.ucb_beta)
        return dict(info)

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
        min_score = min(clean)
        spread = max_score - min_score
        if spread <= 1e-9:
            choice = self.rng.randrange(n)
            return choice, choice != greedy
        # Scale-normalized (relative) temperature so upgrade/crate/shop/hextech
        # share one consistent exploration profile despite a >100x Q-gap span.
        temp_eff = max(1e-9, self.temperature * spread)
        weights = [
            math.exp(max(-60.0, min(60.0, (score - max_score) / temp_eff)))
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

    def _select_shop_candidate(
        self, candidates: Sequence[Mapping[str, Any]]
    ) -> dict[str, Any]:
        """Select a shop action while preventing random eps/temp noise from triggering absorbing ``go``.

        - Compute greedy argmax over ALL candidates (including ``go``).
        - If greedy is ``go`` (the model intentionally wants to leave), return ``go`` (explore=False).
        - Otherwise, if ANY non-``go`` candidate exists (``buy``, ``lock``, or ``reroll``),
          sample/explore strictly within the non-``go`` subset.
        - Only when ``candidates`` contains no non-``go`` candidate does ``go`` remain.
        """
        if not candidates:
            return {"action": "go", "index": -1, "explore": False, "score": 0.0}
        clean_scores = [_finite(c.get("score", 0.0), 0.0) for c in candidates]
        greedy_pos = max(range(len(candidates)), key=lambda i: clean_scores[i])
        greedy_cand = candidates[greedy_pos]
        if str(greedy_cand.get("action", "")) == "go":
            return {
                "action": "go",
                "index": int(greedy_cand.get("index", -1)),
                "explore": False,
                "score": float(clean_scores[greedy_pos]),
            }
        non_go = [c for c in candidates if str(c.get("action", "")) != "go"]
        if not non_go:
            return {
                "action": str(greedy_cand.get("action", "go")),
                "index": int(greedy_cand.get("index", -1)),
                "explore": False,
                "score": float(clean_scores[greedy_pos]),
            }
        sub_scores = [_finite(c.get("score", 0.0), 0.0) for c in non_go]
        choice_pos, explored = self._sample_index(sub_scores)
        chosen = non_go[choice_pos]
        return {
            "action": str(chosen["action"]),
            "index": int(chosen["index"]),
            "explore": bool(explored),
            "score": float(chosen["score"]),
        }

    def _select_upgrade_candidate(
        self, candidates: Sequence[Mapping[str, Any]]
    ) -> dict[str, Any]:
        """Select an upgrade action without letting eps/temp noise accidentally trigger ``reroll``.

        Symmetric to ``_select_shop_candidate``'s guard against accidental ``go``:
        - Compute greedy argmax over ALL candidates (including ``reroll``).
        - If greedy is ``reroll`` (model genuinely judges the panel worse than rerolling),
          return ``reroll`` (explore=False).
        - Otherwise, explore strictly within the ``pick`` subset so good panels (e.g. tier=3)
          are never randomly rerolled by scale-normalized temperature noise.
        """
        if not candidates:
            return {"action": "pick", "index": -1, "explore": False, "score": 0.0}
        clean_scores = [_finite(c.get("score", 0.0), 0.0) for c in candidates]
        greedy_pos = max(range(len(candidates)), key=lambda i: clean_scores[i])
        greedy_cand = candidates[greedy_pos]
        if str(greedy_cand.get("action", "")) == "reroll":
            return {
                "action": "reroll",
                "index": int(greedy_cand.get("index", -1)),
                "explore": False,
                "score": float(clean_scores[greedy_pos]),
            }
        picks = [c for c in candidates if str(c.get("action", "")) != "reroll"]
        if not picks:
            return {
                "action": str(greedy_cand.get("action", "pick")),
                "index": int(greedy_cand.get("index", -1)),
                "explore": False,
                "score": float(clean_scores[greedy_pos]),
            }
        sub_scores = [_finite(c.get("score", 0.0), 0.0) for c in picks]
        choice_pos, explored = self._sample_index(sub_scores)
        chosen = picks[choice_pos]
        return {
            "action": str(chosen["action"]),
            "index": int(chosen["index"]),
            "explore": bool(explored),
            "score": float(chosen["score"]),
        }

    def _forward_states(self, states: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        with self._model_lock:
            models = list(self.models)
            primary = self.model
            ucb_beta = float(self.ucb_beta)

        state_list = list(states)
        if not state_list:
            device = self.device
            return {
                "state_h": torch.zeros((0, primary.d_model), device=device),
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
            if len(models) <= 1:
                return primary(batch)
            member_outs = [m(batch) for m in models]
            q_stack = torch.stack([out["q_min"] for out in member_outs], dim=0)
            q_mean = q_stack.mean(dim=0)
            q_std = q_stack.std(dim=0, unbiased=False)
            q_agg = q_mean + ucb_beta * q_std
            # Symmetric twin-average (no min(q1,q2) pessimism, no UCB bonus) for fair
            # comparison against single-head meta_mlp actions such as upgrade_reroll.
            q_twin_mean = torch.stack(
                [0.5 * (out["q1"] + out["q2"]) for out in member_outs], dim=0
            ).mean(dim=0)
            return {
                "state_h": member_outs[0]["state_h"],
                "q_min": q_agg,
                "q_mean": q_mean,
                "q_twin_mean": q_twin_mean,
                "q_std": q_std,
                "member_state_h": [out["state_h"] for out in member_outs],
                "_models": models,
                "_ucb_beta": ucb_beta,
            }

    def _score_meta_outputs(
        self,
        outputs: Mapping[str, Any],
        meta_feats: torch.Tensor,
        *,
        include_ucb: bool = True,
        return_std: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        with self._model_lock:
            primary = self.model
        member_h = outputs.get("member_state_h")
        models = outputs.get("_models")
        if (
            not isinstance(member_h, list)
            or not isinstance(models, list)
            or len(models) <= 1
            or len(member_h) != len(models)
        ):
            with torch.no_grad():
                mf = meta_feats[..., : int(getattr(primary, "meta_feat_dim", meta_feats.shape[-1]))]
                mean_out = primary.score_meta_action(outputs["state_h"][0:1], mf)
                if return_std:
                    return mean_out, torch.zeros_like(mean_out)
                return mean_out
        ucb_beta = float(outputs.get("_ucb_beta", self.ucb_beta)) if include_ucb else 0.0
        with torch.no_grad():
            scores = torch.stack(
                [
                    m.score_meta_action(
                        h[0:1],
                        meta_feats[..., : int(getattr(m, "meta_feat_dim", meta_feats.shape[-1]))],
                    )
                    for m, h in zip(models, member_h)
                ],
                dim=0,
            )
            mean_scores = scores.mean(dim=0)
            std_scores = scores.std(dim=0, unbiased=False)
            if return_std:
                out_scores = mean_scores if not include_ucb else (mean_scores + ucb_beta * std_scores)
                return out_scores, std_scores
            if not include_ucb:
                return mean_scores
            return mean_scores + ucb_beta * std_scores

    def _score_lock_outputs(
        self,
        outputs: Mapping[str, Any],
        item_slice_start: int,
        lock_feats_batch: torch.Tensor,
    ) -> torch.Tensor:
        with self._model_lock:
            primary = self.model
        member_h = outputs.get("member_state_h")
        models = outputs.get("_models")
        n_items = int(lock_feats_batch.shape[0])
        if (
            not isinstance(member_h, list)
            or not isinstance(models, list)
            or len(models) <= 1
            or len(member_h) != len(models)
        ):
            h_base = outputs["state_h"][0:1].expand(n_items, -1)
            h_items = outputs["state_h"][item_slice_start:]
            with torch.no_grad():
                return primary.score_lock_action(h_base, h_items, lock_feats_batch)
        ucb_beta = float(outputs.get("_ucb_beta", self.ucb_beta))
        with torch.no_grad():
            scores = torch.stack(
                [
                    m.score_lock_action(
                        h[0:1].expand(n_items, -1),
                        h[item_slice_start:],
                        lock_feats_batch,
                    )
                    for m, h in zip(models, member_h)
                ],
                dim=0,
            )
            return scores.mean(dim=0) + ucb_beta * scores.std(dim=0, unbiased=False)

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
        candidates: list[dict[str, Any]] = []
        for entry in self.catalog.augments:
            aug_id = str(entry.get("id", "") or "")
            if not aug_id or aug_id in held or aug_id in shown_ids:
                continue
            if aug_id in AVOID_HEXTECH_IDS:
                continue
            if self._augment_tier(entry) != tier:
                continue
            candidates.append(entry)
        if len(candidates) <= limit:
            return candidates
        # Deterministic evenly-strided coverage across the whole tier pool
        # (replaces biased first-16-alphabetically slice).
        step = len(candidates) / float(limit)
        return [candidates[min(len(candidates) - 1, int(i * step))] for i in range(limit)]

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
        avoid_ids = effective_avoid_hextech_ids(parsed)
        safe_pickable = [
            item for item in pickable if item["id"] not in avoid_ids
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
            escape = (
                [item for item in rerollable if item["id"] in AVOID_HEXTECH_IDS]
                or [item for item in rerollable if item["id"] in avoid_ids]
                or rerollable
            )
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
        meta_q = self._score_meta_outputs(
            outputs, self._meta_feats_tensor(req, build_state)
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
        # meta_q[:, 3] predicts reroll advantage q_target - V(s) (higher = reroll better).
        # Reroll only when pool offers positive expected upside AND (expected_gain + bonus > 0).
        should_reroll = expected_gain > 0.0 and (expected_gain + bonus > 0.0)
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

    @staticmethod
    def _can_buy_second_offer(state_after_first: Mapping[str, Any], offer: Mapping[str, Any], price: float) -> bool:
        gold_left = max(0.0, _finite(state_after_first.get("gold", 0.0), 0.0))
        if gold_left + 1e-9 < float(price):
            return False
        kind = str(offer.get("kind", "") or "").strip().lower()
        oid = str(offer.get("id", "") or offer.get("weapon_id", "") or "")
        is_weapon = kind == "weapon" or oid.startswith("weapon_")
        if not is_weapon:
            return True
        weapons = state_after_first.get("weapons")
        w_list = weapons if isinstance(weapons, list) else []
        slots = max(1, int(_finite(state_after_first.get("weapon_slots", 6), 6)))
        if len(w_list) < slots:
            return True
        # Full slots: only legal if 2-to-1 combine exists with matching (weapon_id, tier < 3).
        new_wid = str(offer.get("weapon_id") or oid)
        new_wid = re.sub(r"_[0-9]+$", "", new_wid)
        new_tier = max(0, min(3, int(_finite(offer.get("tier", 0), 0))))
        if new_tier >= 3:
            return False
        for w in w_list:
            if not isinstance(w, Mapping):
                continue
            w_id = str(w.get("weapon_id") or w.get("my_id") or "")
            w_id = re.sub(r"_[0-9]+$", "", w_id)
            w_tier = max(0, min(3, int(_finite(w.get("tier", 0), 0))))
            if w_id == new_wid and w_tier == new_tier:
                return True
        return False

    def _rerank_chosen_buy_with_2step(
        self,
        build_state: Mapping[str, Any],
        buyables: Sequence[Mapping[str, Any]],
        afterstates: Sequence[Mapping[str, Any]],
        chosen_buy_index: int,
    ) -> int:
        """Zero-bias in-shop 2-step buy-order planner.

        ONLY runs AFTER the policy has already chosen action='buy' (so it NEVER
        inflates 'buy' relative to 'reroll'/'lock'/'go'). Among buyable pairs
        (i -> k), picks the first item i whose best legal 2-step terminal state
        has the highest pure q_twin_mean value (catching 2-to-1 weapon combines,
        set synergies, and discount/economy ordering).
        """
        if len(buyables) < 2:
            return int(chosen_buy_index)
        second_states: list[Mapping[str, Any]] = []
        owners: list[int] = []
        for i in range(len(buyables)):
            st_i = afterstates[i]
            for k in range(len(buyables)):
                if k == i:
                    continue
                off_k = buyables[k]["offer"]
                pr_k = float(buyables[k]["price"])
                if not self._can_buy_second_offer(st_i, off_k, pr_k):
                    continue
                second_states.append(apply_hypothetical_shop_offer(st_i, off_k))
                owners.append(i)
        if not second_states:
            return int(chosen_buy_index)
        out2 = self._forward_states(second_states)
        q2_t = out2.get("q_twin_mean")
        if q2_t is None:
            if "q1" in out2 and "q2" in out2:
                q2_t = 0.5 * (out2["q1"] + out2["q2"])
            else:
                q2_t = out2["q_min"]
        q2_vals = q2_t.detach().cpu().numpy().reshape(-1).tolist()
        best_next: dict[int, float] = {}
        for owner, val in zip(owners, q2_vals):
            v = float(val)
            if owner not in best_next or v > best_next[owner]:
                best_next[owner] = v
        if not best_next:
            return int(chosen_buy_index)
        # Keep the originally chosen item on ties or when it has no valid pair only if strictly better.
        best_owner = max(best_next, key=lambda idx: best_next[idx])
        chosen_pos = next(
            (i for i, it in enumerate(buyables) if int(it["index"]) == int(chosen_buy_index)),
            -1,
        )
        if chosen_pos in best_next and best_next[best_owner] <= best_next[chosen_pos] + 1e-6:
            return int(chosen_buy_index)
        if chosen_pos not in best_next:
            return int(chosen_buy_index)
        return int(buyables[best_owner]["index"])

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
        q_sym_t = outputs.get("q_twin_mean")
        if q_sym_t is not None and "q_std" in outputs:
            q_shop_t = q_sym_t + float(outputs.get("_ucb_beta", self.ucb_beta)) * outputs["q_std"]
        elif q_sym_t is not None:
            q_shop_t = q_sym_t
        elif "q1" in outputs and "q2" in outputs:
            q_shop_t = 0.5 * (outputs["q1"] + outputs["q2"])
        else:
            q_shop_t = outputs["q_min"]
        q_all = q_shop_t.detach().cpu().numpy().reshape(-1).tolist()
        meta_q = self._score_meta_outputs(
            outputs, self._meta_feats_tensor(req, build_state)
        )
        shop_reroll_q = float(meta_q[0, 0].detach().cpu().item())
        shop_go_q = float(meta_q[0, 1].detach().cpu().item())

        candidates: list[dict[str, Any]] = []
        cursor = 1
        for item in buyables:
            candidates.append(
                {"action": "buy", "index": int(item["index"]), "score": float(q_all[cursor])}
            )
            cursor += 1
        if lockables:
            lock_feats_batch = torch.from_numpy(
                np.stack(
                    [
                        extract_lock_feats(it["offer"], req, build_state)
                        for it in lockables
                    ],
                    axis=0,
                )
            ).to(device=self.device, dtype=torch.float32)
            lock_q = (
                self._score_lock_outputs(
                    outputs, 1 + len(buyables), lock_feats_batch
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

        all_locked = len(parsed) >= 4 and all(item["locked"] for item in parsed)
        can_reroll = _as_bool(req.get("can_reroll", False)) and (not all_locked)
        reroll_price = max(0.0, _finite(req.get("reroll_price", 0.0), 0.0))
        if can_reroll and gold + 1e-9 >= reroll_price:
            candidates.append(
                {"action": "reroll", "index": -1, "score": shop_reroll_q}
            )
        # Game-rule dominance: never leave the shop when a 0-cost free reroll is available.
        is_free_reroll = can_reroll and reroll_price <= 0.0
        if not is_free_reroll:
            candidates.append({"action": "go", "index": -1, "score": shop_go_q})

        picked = self._select_shop_candidate(candidates)
        if (
            getattr(self, "shop_buy_order_lookahead", False)
            and picked.get("action") == "buy"
            and len(buyables) >= 2
        ):
            new_idx = self._rerank_chosen_buy_with_2step(
                build_state, buyables, states[1 : 1 + len(buyables)], int(picked["index"])
            )
            picked["index"] = int(new_idx)
        return picked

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
        reroll_allowed = (
            bool(getattr(self, "allow_upgrade_reroll", True))
            and can_reroll
            and gold + 1e-9 >= reroll_price
        )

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

        paid_state = copy.deepcopy(dict(build_state))
        _new_g = max(0.0, gold - reroll_price)
        paid_state["gold"] = (
            int(_new_g)
            if isinstance(build_state.get("gold", 0), int)
            and not isinstance(build_state.get("gold", 0), bool)
            and float(_new_g).is_integer()
            else float(_new_g)
        )
        states: list[Mapping[str, Any]] = [build_state, paid_state]
        for item in parsed:
            states.append(
                apply_effects_to_state(build_state, item["offer"].get("effects"))
            )
        outputs = self._forward_states(states)
        # Symmetric comparison: compare twin-average Q (no min(q1,q2) pessimism)
        # against meta mean (no UCB optimism bonus on high-variance single-head upgrade_reroll).
        q_sym_t = outputs.get("q_twin_mean")
        if q_sym_t is None:
            if "q1" in outputs and "q2" in outputs:
                q_sym_t = 0.5 * (outputs["q1"] + outputs["q2"])
            else:
                q_sym_t = outputs["q_min"]
        q_all = q_sym_t.detach().cpu().numpy().reshape(-1).tolist()
        meta_q, meta_std = self._score_meta_outputs(
            outputs,
            self._meta_feats_tensor(req, build_state),
            include_ucb=False,
            return_std=True,
        )
        raw_meta_up = float(meta_q[0, 2].detach().cpu().item())
        std_meta_up = float(meta_std[0, 2].detach().cpu().item())
        use_adv_paid = (
            getattr(self, "checkpoint_info", {}).get("upgrade_reroll_mode") == "adv_paid"
        )
        if use_adv_paid:
            # PBRL/EDAC lower confidence bound (LCB): penalize OOD ensemble disagreement
            # on sparse high-cost/multi-reroll upgrade states without hard-coded rules.
            pess_beta = float(getattr(self, "upgrade_reroll_pess_beta", 1.5))
            upgrade_reroll_q = float(q_all[1]) + (raw_meta_up - pess_beta * std_meta_up)
        else:
            upgrade_reroll_q = raw_meta_up

        candidates: list[dict[str, Any]] = []
        for i, item in enumerate(parsed):
            score = float(q_all[2 + i])
            candidates.append(
                {"action": "pick", "index": int(item["index"]), "score": score}
            )
        if reroll_allowed:
            candidates.append(
                {"action": "reroll", "index": -1, "score": upgrade_reroll_q}
            )

        return self._select_upgrade_candidate(candidates)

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

    # ------------------------------------------------------------------
    # Batched GPU inference for Dyna simulation rollouts
    # ------------------------------------------------------------------
    def _score_meta_batch_outputs(
        self,
        outputs: Mapping[str, Any],
        base_indices: Sequence[int],
        meta_feats_batch: torch.Tensor,
        *,
        include_ucb: bool = True,
        return_std: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        with self._model_lock:
            primary = self.model
        idx_t = torch.tensor(list(base_indices), dtype=torch.long, device=self.device)
        member_h = outputs.get("member_state_h")
        models = outputs.get("_models")
        if (
            not isinstance(member_h, list)
            or not isinstance(models, list)
            or len(models) <= 1
            or len(member_h) != len(models)
        ):
            with torch.no_grad():
                mf = meta_feats_batch[..., : int(getattr(primary, "meta_feat_dim", meta_feats_batch.shape[-1]))]
                mean_out = primary.score_meta_action(
                    outputs["state_h"].index_select(0, idx_t), mf
                )
                if return_std:
                    return mean_out, torch.zeros_like(mean_out)
                return mean_out
        ucb_beta = float(outputs.get("_ucb_beta", self.ucb_beta)) if include_ucb else 0.0
        with torch.no_grad():
            scores = torch.stack(
                [
                    m.score_meta_action(
                        h.index_select(0, idx_t),
                        meta_feats_batch[..., : int(getattr(m, "meta_feat_dim", meta_feats_batch.shape[-1]))],
                    )
                    for m, h in zip(models, member_h)
                ],
                dim=0,
            )
            mean_scores = scores.mean(dim=0)
            std_scores = scores.std(dim=0, unbiased=False)
            if return_std:
                out_scores = mean_scores if not include_ucb else (mean_scores + ucb_beta * std_scores)
                return out_scores, std_scores
            if not include_ucb:
                return mean_scores
            return mean_scores + ucb_beta * std_scores

    def _score_lock_batch_outputs(
        self,
        outputs: Mapping[str, Any],
        lock_base_indices: Sequence[int],
        lock_item_indices: Sequence[int],
        lock_feats_batch: torch.Tensor,
    ) -> torch.Tensor:
        with self._model_lock:
            primary = self.model
        b_idx = torch.tensor(list(lock_base_indices), dtype=torch.long, device=self.device)
        i_idx = torch.tensor(list(lock_item_indices), dtype=torch.long, device=self.device)
        member_h = outputs.get("member_state_h")
        models = outputs.get("_models")
        if (
            not isinstance(member_h, list)
            or not isinstance(models, list)
            or len(models) <= 1
            or len(member_h) != len(models)
        ):
            with torch.no_grad():
                return primary.score_lock_action(
                    outputs["state_h"].index_select(0, b_idx),
                    outputs["state_h"].index_select(0, i_idx),
                    lock_feats_batch,
                )
        ucb_beta = float(outputs.get("_ucb_beta", self.ucb_beta))
        with torch.no_grad():
            scores = torch.stack(
                [
                    m.score_lock_action(
                        h.index_select(0, b_idx),
                        h.index_select(0, i_idx),
                        lock_feats_batch,
                    )
                    for m, h in zip(models, member_h)
                ],
                dim=0,
            )
            return scores.mean(dim=0) + ucb_beta * scores.std(dim=0, unbiased=False)

    def decide_menu_batch(
        self, reqs: Sequence[Mapping[str, Any]]
    ) -> list[dict[str, Any]]:
        req_list = list(reqs)
        if not req_list:
            return []
        if len(req_list) == 1:
            return [self.decide_menu(req_list[0])]
        results: list[dict[str, Any] | None] = [None] * len(req_list)
        all_states: list[Mapping[str, Any]] = []
        weapon_meta: list[tuple[int, list[tuple[int, Mapping[str, Any]]], int, int]] = []
        for r_idx, req in enumerate(req_list):
            kind = str(req.get("kind", "") or "").strip().lower()
            options_raw = req.get("options")
            options = [
                (pos, raw)
                for pos, raw in enumerate(options_raw if isinstance(options_raw, list) else [])
                if isinstance(raw, Mapping)
            ]
            if kind != "weapon" or not options:
                results[r_idx] = self.decide_menu(req)
                continue
            char_id = str(req.get("character_id", "") or "")
            start = len(all_states)
            for _, raw in options:
                all_states.append(
                    apply_hypothetical_starting_weapon(char_id, raw, self.target_danger)
                )
            weapon_meta.append((r_idx, options, start, len(options)))

        if weapon_meta:
            outputs = self._forward_states(all_states)
            q_all = outputs["q_min"].detach().cpu().numpy().reshape(-1).tolist()
            for r_idx, options, start, count in weapon_meta:
                scores = [float(q_all[start + i]) for i in range(count)]
                choice_pos, explored = self._sample_index(scores)
                pos, raw = options[choice_pos]
                results[r_idx] = {
                    "action": "pick",
                    "index": int(self._offer_index(raw, pos)),
                    "explore": bool(explored),
                    "score": float(scores[choice_pos]),
                }
        return [r if r is not None else {"action": "pick", "index": -1} for r in results]

    def decide_hextech_batch(
        self, reqs: Sequence[Mapping[str, Any]]
    ) -> list[dict[str, Any]]:
        req_list = list(reqs)
        if not req_list:
            return []
        if len(req_list) == 1:
            return [self.decide_hextech(req_list[0])]

        results: list[dict[str, Any] | None] = [None] * len(req_list)
        all_states: list[Mapping[str, Any]] = []
        meta_feats_list: list[np.ndarray] = []
        base_indices: list[int] = []
        pending: list[dict[str, Any]] = []

        for r_idx, req in enumerate(req_list):
            offers_raw = req.get("offers")
            offers = [
                (pos, raw)
                for pos, raw in enumerate(offers_raw if isinstance(offers_raw, list) else [])
                if isinstance(raw, Mapping)
            ]
            if not offers:
                results[r_idx] = {
                    "action": "pick",
                    "index": -1,
                    "explore": False,
                    "score": 0.0,
                    "expected_reroll_gain": 0.0,
                }
                continue
            build_state = req.get("build_state")
            if not isinstance(build_state, Mapping):
                build_state = {}
            rerolls_left = max(0, int(_finite(req.get("rerolls_left", 0), 0)))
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
            tier = str(req.get("tier", "") or "").strip().lower()
            if tier not in TIER_BONUS_KEYS:
                tier = parsed[0]["tier"]
            shown_ids = {item["id"] for item in parsed}
            pool_entries = self._hextech_pool(tier, build_state, shown_ids, 16)
            base_idx = len(all_states)
            all_states.append(build_state)
            for item in parsed:
                all_states.append(apply_hypothetical_hextech(build_state, item["id"]))
            for entry in pool_entries:
                aug_id = str(entry.get("id", "") or "")
                all_states.append(apply_hypothetical_hextech(build_state, aug_id))
            meta_pos = len(base_indices)
            base_indices.append(base_idx)
            meta_feats_list.append(extract_meta_feats(req, build_state))
            pending.append(
                {
                    "r_idx": r_idx,
                    "parsed": parsed,
                    "rerolls_left": rerolls_left,
                    "base_idx": base_idx,
                    "n_pool": len(pool_entries),
                    "meta_pos": meta_pos,
                }
            )

        if pending:
            outputs = self._forward_states(all_states)
            q_all = np.asarray(
                outputs["q_min"].detach().cpu().numpy(), dtype=np.float64
            ).reshape(-1).tolist()
            meta_batch = torch.from_numpy(np.stack(meta_feats_list, axis=0)).to(
                device=self.device, dtype=torch.float32
            )
            meta_q_all = (
                self._score_meta_batch_outputs(outputs, base_indices, meta_batch)
                .detach()
                .cpu()
                .numpy()
            )
            for info in pending:
                parsed = info["parsed"]
                rerolls_left = info["rerolls_left"]
                base_idx = info["base_idx"]
                n_parsed = len(parsed)
                n_pool = info["n_pool"]
                offer_scores = [float(q_all[base_idx + 1 + i]) for i in range(n_parsed)]
                pool_scores = [
                    float(q_all[base_idx + 1 + n_parsed + i]) for i in range(n_pool)
                ]
                score_by_index = {
                    item["index"]: offer_scores[i] for i, item in enumerate(parsed)
                }
                pickable = [item for item in parsed if item["can_pick"]]
                rerollable = [item for item in parsed if item["can_reroll"]]
                avoid_ids = effective_avoid_hextech_ids(parsed)
                safe_pickable = [
                    item for item in pickable if item["id"] not in avoid_ids
                ]
                blocked_rerollable = [
                    item for item in rerollable if not item["can_pick"]
                ]
                r_idx = info["r_idx"]

                if rerolls_left > 0 and blocked_rerollable:
                    weakest = min(
                        blocked_rerollable,
                        key=lambda item: score_by_index.get(item["index"], 0.0),
                    )
                    results[r_idx] = {
                        "action": "reroll",
                        "index": int(weakest["index"]),
                        "explore": False,
                        "score": float(score_by_index.get(weakest["index"], 0.0)),
                        "expected_reroll_gain": 0.0,
                    }
                    continue
                if rerolls_left > 0 and not safe_pickable and rerollable:
                    escape = (
                        [item for item in rerollable if item["id"] in AVOID_HEXTECH_IDS]
                        or [item for item in rerollable if item["id"] in avoid_ids]
                        or rerollable
                    )
                    weakest = min(
                        escape, key=lambda item: score_by_index.get(item["index"], 0.0)
                    )
                    results[r_idx] = {
                        "action": "reroll",
                        "index": int(weakest["index"]),
                        "explore": False,
                        "score": float(score_by_index.get(weakest["index"], 0.0)),
                        "expected_reroll_gain": 0.0,
                    }
                    continue
                if rerolls_left <= 0 or not rerollable:
                    if not safe_pickable:
                        results[r_idx] = {
                            "action": "pick",
                            "index": -1,
                            "explore": False,
                            "score": 0.0,
                            "expected_reroll_gain": 0.0,
                        }
                        continue
                    scores = [score_by_index[item["index"]] for item in safe_pickable]
                    choice_pos, explored = self._sample_index(scores)
                    chosen = safe_pickable[choice_pos]
                    results[r_idx] = {
                        "action": "pick",
                        "index": int(chosen["index"]),
                        "explore": bool(explored),
                        "score": float(scores[choice_pos]),
                        "expected_reroll_gain": 0.0,
                    }
                    continue

                bonus = float(meta_q_all[info["meta_pos"], 3])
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
                if expected_gain > 0.0 and (expected_gain + bonus > 0.0):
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
                    results[r_idx] = {
                        "action": "reroll",
                        "index": int(weakest["index"]),
                        "explore": False,
                        "score": float(best_q),
                        "expected_reroll_gain": float(expected_gain),
                    }
                    continue
                if (
                    best_item["index"] != safe_ranked[choice_pos][0]["index"]
                    and self.temperature <= 1e-9
                    and self.epsilon <= 0.0
                ):
                    choice_pos = next(
                        i
                        for i, (item, _) in enumerate(safe_ranked)
                        if item["index"] == best_item["index"]
                    )
                chosen_item, chosen_score = safe_ranked[choice_pos]
                results[r_idx] = {
                    "action": "pick",
                    "index": int(chosen_item["index"]),
                    "explore": bool(explored),
                    "score": float(chosen_score),
                    "expected_reroll_gain": float(expected_gain),
                }

        return [
            r
            if r is not None
            else {"action": "pick", "index": -1, "explore": False, "score": 0.0}
            for r in results
        ]

    def decide_upgrade_batch(
        self, reqs: Sequence[Mapping[str, Any]]
    ) -> list[dict[str, Any]]:
        req_list = list(reqs)
        if not req_list:
            return []
        if len(req_list) == 1:
            return [self.decide_upgrade(req_list[0])]

        results: list[dict[str, Any] | None] = [None] * len(req_list)
        all_states: list[Mapping[str, Any]] = []
        base_indices: list[int] = []
        meta_feats_list: list[np.ndarray] = []
        pending: list[dict[str, Any]] = []

        for r_idx, req in enumerate(req_list):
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
            reroll_allowed = (
            bool(getattr(self, "allow_upgrade_reroll", True))
            and can_reroll
            and gold + 1e-9 >= reroll_price
        )
            parsed = [
                {"index": self._offer_index(raw, pos), "offer": raw}
                for pos, raw in offers
                if _as_bool(raw.get("can_pick", True))
            ]
            if not parsed:
                results[r_idx] = (
                    {"action": "reroll", "index": -1, "explore": False, "score": 0.0}
                    if reroll_allowed
                    else {"action": "pick", "index": -1, "explore": False, "score": 0.0}
                )
                continue
            paid_state = copy.deepcopy(dict(build_state))
            _new_g = max(0.0, gold - reroll_price)
            paid_state["gold"] = (
                int(_new_g)
                if isinstance(build_state.get("gold", 0), int)
                and not isinstance(build_state.get("gold", 0), bool)
                and float(_new_g).is_integer()
                else float(_new_g)
            )
            base_idx = len(all_states)
            all_states.append(build_state)
            all_states.append(paid_state)
            for item in parsed:
                all_states.append(
                    apply_effects_to_state(build_state, item["offer"].get("effects"))
                )
            meta_pos = len(base_indices)
            base_indices.append(base_idx)
            meta_feats_list.append(extract_meta_feats(req, build_state))
            pending.append(
                {
                    "r_idx": r_idx,
                    "parsed": parsed,
                    "base_idx": base_idx,
                    "meta_pos": meta_pos,
                    "reroll_allowed": reroll_allowed,
                }
            )

        if pending:
            outputs = self._forward_states(all_states)
            q_sym_t = outputs.get("q_twin_mean")
            if q_sym_t is None:
                if "q1" in outputs and "q2" in outputs:
                    q_sym_t = 0.5 * (outputs["q1"] + outputs["q2"])
                else:
                    q_sym_t = outputs["q_min"]
            q_all = q_sym_t.detach().cpu().numpy().reshape(-1).tolist()
            meta_batch = torch.from_numpy(np.stack(meta_feats_list, axis=0)).to(
                device=self.device, dtype=torch.float32
            )
            meta_q_t, meta_std_t = self._score_meta_batch_outputs(
                outputs, base_indices, meta_batch, include_ucb=False, return_std=True
            )
            meta_q_all = meta_q_t.detach().cpu().numpy()
            meta_std_all = meta_std_t.detach().cpu().numpy()
            use_adv_paid = (
                getattr(self, "checkpoint_info", {}).get("upgrade_reroll_mode") == "adv_paid"
            )
            pess_beta = float(getattr(self, "upgrade_reroll_pess_beta", 1.5))
            for info in pending:
                parsed = info["parsed"]
                base_idx = info["base_idx"]
                candidates = [
                    {
                        "action": "pick",
                        "index": int(item["index"]),
                        "score": float(q_all[base_idx + 2 + i]),
                    }
                    for i, item in enumerate(parsed)
                ]
                if info["reroll_allowed"]:
                    raw_meta_up = float(meta_q_all[info["meta_pos"], 2])
                    std_meta_up = float(meta_std_all[info["meta_pos"], 2])
                    rr_score = (
                        float(q_all[base_idx + 1]) + (raw_meta_up - pess_beta * std_meta_up)
                        if use_adv_paid
                        else raw_meta_up
                    )
                    candidates.append(
                        {
                            "action": "reroll",
                            "index": -1,
                            "score": rr_score,
                        }
                    )
                results[info["r_idx"]] = self._select_upgrade_candidate(candidates)

        return [
            r
            if r is not None
            else {"action": "pick", "index": -1, "explore": False, "score": 0.0}
            for r in results
        ]

    def decide_crate_batch(
        self, reqs: Sequence[Mapping[str, Any]]
    ) -> list[dict[str, Any]]:
        req_list = list(reqs)
        if not req_list:
            return []
        if len(req_list) == 1:
            return [self.decide_crate(req_list[0])]

        all_states: list[Mapping[str, Any]] = []
        for req in req_list:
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
            all_states.append(take_state)
            all_states.append(recycle_state)

        outputs = self._forward_states(all_states)
        scores = outputs["q_min"].detach().cpu().numpy().reshape(-1).tolist()
        results: list[dict[str, Any]] = []
        for i in range(len(req_list)):
            take_score = float(scores[2 * i])
            recycle_score = float(scores[2 * i + 1])
            choice_pos, explored = self._sample_index([take_score, recycle_score])
            action = "take" if choice_pos == 0 else "recycle"
            results.append(
                {
                    "action": action,
                    "explore": bool(explored),
                    "score": float(take_score if action == "take" else recycle_score),
                }
            )
        return results

    def decide_shop_batch(
        self, reqs: Sequence[Mapping[str, Any]]
    ) -> list[dict[str, Any]]:
        req_list = list(reqs)
        if not req_list:
            return []
        if len(req_list) == 1:
            return [self.decide_shop(req_list[0])]

        all_states: list[Mapping[str, Any]] = []
        base_indices: list[int] = []
        meta_feats_list: list[np.ndarray] = []
        lock_base_indices: list[int] = []
        lock_item_indices: list[int] = []
        lock_feats_list: list[np.ndarray] = []
        pending: list[dict[str, Any]] = []

        for r_idx, req in enumerate(req_list):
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
            all_locked = len(parsed) >= 4 and all(item["locked"] for item in parsed)
            can_reroll = _as_bool(req.get("can_reroll", False)) and (not all_locked)
            reroll_price = max(0.0, _finite(req.get("reroll_price", 0.0), 0.0))

            base_idx = len(all_states)
            all_states.append(build_state)
            buy_start = len(all_states)
            for item in buyables:
                all_states.append(apply_hypothetical_shop_offer(build_state, item["offer"]))
            lock_slice_start = len(lock_feats_list)
            for item in lockables:
                hypothetical = dict(item["offer"])
                hypothetical["price"] = 0.0
                lock_base_indices.append(base_idx)
                lock_item_indices.append(len(all_states))
                all_states.append(apply_hypothetical_shop_offer(build_state, hypothetical))
                lock_feats_list.append(extract_lock_feats(item["offer"], req, build_state))

            meta_pos = len(base_indices)
            base_indices.append(base_idx)
            meta_feats_list.append(extract_meta_feats(req, build_state))
            pending.append(
                {
                    "r_idx": r_idx,
                    "buyables": buyables,
                    "lockables": lockables,
                    "buy_start": buy_start,
                    "lock_slice_start": lock_slice_start,
                    "meta_pos": meta_pos,
                    "can_reroll": can_reroll,
                    "reroll_price": reroll_price,
                    "gold": gold,
                }
            )

        outputs = self._forward_states(all_states)
        q_sym_t = outputs.get("q_twin_mean")
        if q_sym_t is not None and "q_std" in outputs:
            q_shop_t = q_sym_t + float(outputs.get("_ucb_beta", self.ucb_beta)) * outputs["q_std"]
        elif q_sym_t is not None:
            q_shop_t = q_sym_t
        elif "q1" in outputs and "q2" in outputs:
            q_shop_t = 0.5 * (outputs["q1"] + outputs["q2"])
        else:
            q_shop_t = outputs["q_min"]
        q_all = q_shop_t.detach().cpu().numpy().reshape(-1).tolist()
        meta_batch = torch.from_numpy(np.stack(meta_feats_list, axis=0)).to(
            device=self.device, dtype=torch.float32
        )
        meta_q_all = (
            self._score_meta_batch_outputs(outputs, base_indices, meta_batch)
            .detach()
            .cpu()
            .numpy()
        )
        lock_q_all: list[float] = []
        if lock_feats_list:
            lock_batch = torch.from_numpy(np.stack(lock_feats_list, axis=0)).to(
                device=self.device, dtype=torch.float32
            )
            lock_q_all = (
                self._score_lock_batch_outputs(
                    outputs, lock_base_indices, lock_item_indices, lock_batch
                )
                .detach()
                .cpu()
                .numpy()
                .reshape(-1)
                .tolist()
            )

        results: list[dict[str, Any]] = []
        for info in pending:
            candidates: list[dict[str, Any]] = []
            buy_start = info["buy_start"]
            buy_items = info["buyables"]
            for i, item in enumerate(buy_items):
                candidates.append(
                    {
                        "action": "buy",
                        "index": int(item["index"]),
                        "score": float(q_all[buy_start + i]),
                    }
                )
            ls = info["lock_slice_start"]
            for j, item in enumerate(info["lockables"]):
                candidates.append(
                    {
                        "action": "lock",
                        "index": int(item["index"]),
                        "score": float(lock_q_all[ls + j]),
                    }
                )
            can_reroll = info["can_reroll"]
            reroll_price = info["reroll_price"]
            gold = info["gold"]
            meta_pos = info["meta_pos"]
            if can_reroll and gold + 1e-9 >= reroll_price:
                candidates.append(
                    {
                        "action": "reroll",
                        "index": -1,
                        "score": float(meta_q_all[meta_pos, 0]),
                    }
                )
            is_free_reroll = can_reroll and reroll_price <= 0.0
            if not is_free_reroll:
                candidates.append(
                    {
                        "action": "go",
                        "index": -1,
                        "score": float(meta_q_all[meta_pos, 1]),
                    }
                )
            picked = self._select_shop_candidate(candidates)
            if (
                getattr(self, "shop_buy_order_lookahead", False)
                and picked.get("action") == "buy"
                and len(buy_items) >= 2
            ):
                picked["index"] = int(
                    self._rerank_chosen_buy_with_2step(
                        all_states[buy_start - 1],
                        buy_items,
                        all_states[buy_start : buy_start + len(buy_items)],
                        int(picked["index"]),
                    )
                )
            results.append(picked)
        return results


__all__ = ["PureRLPolicy"]

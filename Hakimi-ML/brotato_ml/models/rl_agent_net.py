"""Compact regularized Twin-Q + Expectile-V + Meta-Action RL network."""

from __future__ import annotations

from typing import Any, Mapping

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..features import (
    ARMOR_K,
    CHAR_MECH_DIM,
    CONTEXT_DIM,
    DODGE_CAP,
    HEXTECH_FEAT_DIM,
    ITEM_TAG_DIM,
    NUM_CHAR_BUCKETS,
    STATS_FEAT_DIM,
    WEAPON_FEAT_DIM,
)


META_FEAT_DIM = 9
LOCK_FEAT_DIM = 6


def _mlp(in_dim: int, hidden_dim: int, out_dim: int, dropout: float = 0.0) -> nn.Sequential:
    layers: list[nn.Module] = [
        nn.Linear(in_dim, hidden_dim),
        nn.GELU(),
        nn.LayerNorm(hidden_dim),
    ]
    if dropout > 0.0:
        layers.append(nn.Dropout(dropout))
    layers.append(nn.Linear(hidden_dim, out_dim))
    return nn.Sequential(*layers)


def _masked_pool(tokens: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    valid = mask.bool()
    mask_f = valid.to(dtype=tokens.dtype).unsqueeze(-1)
    count = mask_f.sum(dim=1, keepdim=True)
    mean = (tokens * mask_f).sum(dim=1, keepdim=True) / count.clamp_min(1.0)
    has_any = valid.any(dim=1, keepdim=True)
    neg_inf = torch.finfo(tokens.dtype).min
    maxed = tokens.masked_fill(~valid.unsqueeze(-1), neg_inf).max(dim=1, keepdim=True).values
    maxed = torch.where(has_any.unsqueeze(-1), maxed, torch.zeros_like(maxed))
    mean = torch.where(has_any.unsqueeze(-1), mean, torch.zeros_like(mean))
    return mean.squeeze(1), maxed.squeeze(1)


CONTEXT_GOLD_IDX = 2
STATS_ECONOMY_RATIO_IDX = 33
ITEM_UNIQUE_COUNT_IDX = 31
CHAR_MECH_HP_SHOP_IDX = 1
CHAR_MECH_GOLD_TO_HP_IDX = 2


def mask_non_special_gold(
    context_vec: torch.Tensor,
    stats_vec: torch.Tensor,
    char_mech: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pass through gold and economy_ratio for all characters.

    Previously these features were zeroed for non-special characters to discourage
    hoarding, which blinded Q(s) to the purchasing-power cost of spending gold on
    rerolls (making Q(s_{gold - price}) - Q(s) identically 0). Keeping gold visible
    lets Twin-Q price shop/upgrade rerolls honestly end-to-end.
    """
    del char_mech
    return context_vec, stats_vec


class BuildRLNet(nn.Module):
    """Compact joint BuildState encoder with IQL value/Q/meta-action heads."""

    def __init__(
        self,
        num_augments: int,
        *,
        feat_dim: int = HEXTECH_FEAT_DIM,
        d_model: int = 64,
        char_emb_dim: int = 16,
        n_heads: int = 4,
        n_layers: int = 1,
        dim_feedforward: int | None = None,
        dropout: float = 0.20,
        meta_feat_dim: int = META_FEAT_DIM,
        num_mech_items: int = 0,
        num_mech_tokens: int = 0,
        item_mech_table: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        if num_augments < 0:
            raise ValueError("num_augments must be non-negative")
        if feat_dim <= 0:
            raise ValueError("feat_dim must be positive")
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")

        self.num_augments = int(num_augments)
        self.feat_dim = int(feat_dim)
        self.d_model = int(d_model)
        self.dropout = float(dropout)
        self.meta_feat_dim = int(meta_feat_dim)
        self.num_mech_items = max(0, int(num_mech_items))
        self.num_mech_tokens = max(0, int(num_mech_tokens))
        self.vocab_size = self.num_augments + 2
        ff_dim = int(dim_feedforward) if dim_feedforward is not None else d_model * 2

        # Joint BuildState encoder (mirrors JointBuildValueNet).
        self.char_embedding = nn.Embedding(NUM_CHAR_BUCKETS, char_emb_dim)
        self.char_context_encoder = _mlp(
            char_emb_dim + CHAR_MECH_DIM + CONTEXT_DIM, d_model, d_model, dropout
        )
        self.stats_encoder = _mlp(STATS_FEAT_DIM, d_model, d_model, dropout)
        self.item_encoder = _mlp(ITEM_TAG_DIM, d_model, d_model, dropout)
        if self.num_mech_items > 0 and self.num_mech_tokens > 0:
            if item_mech_table is not None:
                tbl = torch.as_tensor(item_mech_table, dtype=torch.float32)
            else:
                tbl = torch.zeros(
                    (self.num_mech_items + 1, self.num_mech_tokens),
                    dtype=torch.float32,
                )
            self.register_buffer("item_mech_table", tbl, persistent=True)
            self.item_mech_proj: nn.Linear | None = nn.Linear(
                self.num_mech_tokens, d_model
            )
        else:
            self.register_buffer(
                "item_mech_table", torch.zeros((1, 0), dtype=torch.float32), persistent=False
            )
            self.item_mech_proj = None

        self.weapon_encoder = _mlp(WEAPON_FEAT_DIM, d_model, d_model, dropout)
        self.weapon_pool_proj = _mlp(d_model * 2, d_model, d_model, dropout)

        self.hextech_id_embedding = nn.Embedding(self.vocab_size, d_model)
        self.hextech_feat_proj = nn.Linear(self.feat_dim, d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=ff_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.hextech_transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=n_layers,
            enable_nested_tensor=False,
        )

        self.fusion_query_encoder = _mlp(d_model * 3, d_model, d_model, dropout)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.cross_norm = nn.LayerNorm(d_model)
        self.fusion_mlp = _mlp(d_model * 4, d_model, d_model, dropout)

        # Residual shared trunk.
        self.trunk = _mlp(d_model, d_model, d_model, dropout)
        self.trunk_norm = nn.LayerNorm(d_model)

        # Value / Twin-Q / auxiliary heads.
        self.v_head = nn.Linear(d_model, 1)
        self.q1_head = _mlp(d_model, d_model, 1, dropout)
        self.q2_head = _mlp(d_model, d_model, 1, dropout)
        self.survive_head = nn.Linear(d_model, 1)
        self.rem_waves_head = nn.Linear(d_model, 1)

        # Learned meta-action network: [state_h, meta_feats] -> 4 Q-values.
        self.meta_mlp = nn.Sequential(
            nn.Linear(d_model + self.meta_feat_dim, d_model),
            nn.GELU(),
            nn.LayerNorm(d_model),
        )
        if dropout > 0.0:
            self.meta_mlp.append(nn.Dropout(dropout))
        self.meta_mlp.append(nn.Linear(d_model, 4))

        # Dedicated learned shop-lock head: [state_h, item_after_h - state_h, lock_feats(6)] -> 1 Q.
        self.lock_mlp = _mlp(d_model * 2 + LOCK_FEAT_DIM, d_model, 1, dropout)

        self._init_weights()
        # Bias toward not locking (1-slot freeze opportunity cost) before positive lock returns are learned.
        nn.init.constant_(self.lock_mlp[-1].bias, -0.05)
        # Strictly zero-initialize residual mechanism projection for lossless warm-start
        # (step-0 output is exactly 0; step-1 receives immediate exact gradients on all tokens).
        if self.item_mech_proj is not None:
            nn.init.zeros_(self.item_mech_proj.weight)
            nn.init.zeros_(self.item_mech_proj.bias)

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def _encode_hextech(
        self,
        hextech_ids: torch.Tensor,
        hextech_feats: torch.Tensor,
        hextech_mask: torch.Tensor,
    ) -> torch.Tensor:
        ids = hextech_ids.long().clamp(0, self.vocab_size - 1)
        tokens = self.hextech_id_embedding(ids) + self.hextech_feat_proj(hextech_feats)
        valid = hextech_mask.bool()
        mask_f = valid.to(dtype=tokens.dtype).unsqueeze(-1)
        tokens = tokens * mask_f
        empty_rows = ~valid.any(dim=1)
        key_padding_mask = (~valid) & (~empty_rows).unsqueeze(1)
        tokens = self.hextech_transformer(tokens, src_key_padding_mask=key_padding_mask)
        return tokens * mask_f

    def encode_state(self, batch: Mapping[str, torch.Tensor]) -> torch.Tensor:
        char_idx = batch["char_idx"]
        char_mech = batch["char_mech"]
        context_vec = batch["context_vec"]
        stats_vec = batch["stats_vec"]
        weapon_feats = batch["weapon_feats"]
        weapon_mask = batch["weapon_mask"]
        hextech_ids = batch["hextech_ids"]
        hextech_feats = batch["hextech_feats"]
        hextech_mask = batch["hextech_mask"]
        item_tags = batch["item_tags"]

        context_vec, stats_vec = mask_non_special_gold(context_vec, stats_vec, char_mech)

        item_tags = item_tags.clone()
        item_tags[:, ITEM_UNIQUE_COUNT_IDX] = 0.0

        char_h = self.char_embedding(char_idx.long().clamp(0, NUM_CHAR_BUCKETS - 1))
        char_context = self.char_context_encoder(
            torch.cat([char_h, char_mech, context_vec], dim=-1)
        )
        stats_h = self.stats_encoder(stats_vec)
        item_h = self.item_encoder(item_tags)
        if (
            self.item_mech_proj is not None
            and "item_mech_ids" in batch
            and "item_mech_counts" in batch
        ):
            m_ids = batch["item_mech_ids"].long().clamp(0, self.num_mech_items)
            m_cnt = batch["item_mech_counts"].to(dtype=self.item_mech_table.dtype).clamp_min(0.0)
            dense_items = torch.zeros(
                (m_ids.shape[0], self.num_mech_items + 1),
                dtype=self.item_mech_table.dtype,
                device=m_ids.device,
            )
            dense_items.scatter_add_(1, m_ids, m_cnt)
            token_counts = dense_items @ self.item_mech_table
            mech_vec = torch.log1p(token_counts.clamp_min(0.0)).to(dtype=item_h.dtype)
            item_h = item_h + self.item_mech_proj(mech_vec)

        w_mask_f = weapon_mask.to(dtype=weapon_feats.dtype)
        w_tokens = self.weapon_encoder(weapon_feats) * w_mask_f.unsqueeze(-1)
        w_mean, w_max = _masked_pool(w_tokens, weapon_mask)
        weapon_summary = self.weapon_pool_proj(torch.cat([w_mean, w_max], dim=-1))

        h_tokens = self._encode_hextech(hextech_ids, hextech_feats, hextech_mask)
        h_mean, _ = _masked_pool(h_tokens, hextech_mask)

        query = self.fusion_query_encoder(
            torch.cat([char_context, stats_h, weapon_summary], dim=-1)
        )
        query = query + item_h
        kv_tokens = torch.cat([w_tokens, h_tokens], dim=1)
        kv_mask = torch.cat([weapon_mask.bool(), hextech_mask.bool()], dim=1)
        kv_empty = ~kv_mask.any(dim=1)
        kv_key_padding_mask = (~kv_mask) & (~kv_empty).unsqueeze(1)
        attn_out, _ = self.cross_attn(
            query.unsqueeze(1),
            kv_tokens,
            kv_tokens,
            key_padding_mask=kv_key_padding_mask,
            need_weights=False,
        )
        attn_out = attn_out.squeeze(1)
        has_kv = kv_mask.any(dim=1, keepdim=True).to(dtype=attn_out.dtype)
        attn_out = attn_out * has_kv
        attn_out = self.cross_norm(attn_out + query)

        fused = self.fusion_mlp(
            torch.cat([query, attn_out, weapon_summary, h_mean], dim=-1)
        )
        trunk_h = self.trunk(fused)
        return self.trunk_norm(trunk_h + fused)

    def forward(self, batch: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        if not isinstance(batch, Mapping):
            raise TypeError("BuildRLNet.forward expects a feature mapping")
        state_h = self.encode_state(batch)
        v = self.v_head(state_h).squeeze(-1)
        q1 = self.q1_head(state_h).squeeze(-1)
        q2 = self.q2_head(state_h).squeeze(-1)
        q_min = torch.minimum(q1, q2)
        next_survive_logit = self.survive_head(state_h).squeeze(-1)
        rem_waves = 20.0 * torch.sigmoid(self.rem_waves_head(state_h).squeeze(-1))
        return {
            "state_h": state_h,
            "v": v,
            "q1": q1,
            "q2": q2,
            "q_min": q_min,
            "next_survive_logit": next_survive_logit,
            "rem_waves": rem_waves,
        }

    def score_meta_action(
        self, state_h: torch.Tensor, meta_feats: torch.Tensor
    ) -> torch.Tensor:
        if state_h.ndim == 1:
            state_h = state_h.unsqueeze(0)
        if meta_feats.ndim == 1:
            meta_feats = meta_feats.unsqueeze(0)
        return self.meta_mlp(torch.cat([state_h, meta_feats], dim=-1))

    def score_lock_action(
        self,
        state_h: torch.Tensor,
        item_after_h: torch.Tensor,
        lock_feats: torch.Tensor,
    ) -> torch.Tensor:
        if state_h.ndim == 1:
            state_h = state_h.unsqueeze(0)
        if item_after_h.ndim == 1:
            item_after_h = item_after_h.unsqueeze(0)
        if lock_feats.ndim == 1:
            lock_feats = lock_feats.unsqueeze(0)
        return self.lock_mlp(
            torch.cat([state_h, item_after_h - state_h, lock_feats], dim=-1)
        ).squeeze(-1)


def expectile_loss(diff: torch.Tensor, tau: float = 0.70, beta: float = 1.0) -> torch.Tensor:
    """Asymmetric Huber (Smooth-L1) loss used for IQL value expectile regression."""
    tau = float(tau)
    beta = max(float(beta), 1e-6)
    weight = torch.where(
        diff > 0,
        torch.full_like(diff, tau),
        torch.full_like(diff, 1.0 - tau),
    )
    abs_diff = diff.abs()
    huber = torch.where(
        abs_diff < beta,
        0.5 * diff.pow(2) / beta,
        abs_diff - 0.5 * beta,
    )
    return weight * huber


def _meta_index(action_type: torch.Tensor) -> torch.Tensor:
    # 1 shop_reroll -> 0, 2 shop_go -> 1, 3 upgrade_reroll -> 2, 4 hextech_reroll -> 3
    return (action_type - 1).clamp(0, 3)


def _masked_smooth_l1(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    weight: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute smooth-L1 mean over masked elements without host synchronization."""
    mask_f = mask.to(dtype=pred.dtype)
    if weight is not None:
        mask_f = mask_f * weight.to(dtype=pred.dtype).clamp_min(0.0)
    count = mask_f.sum()
    per_el = F.smooth_l1_loss(pred, target, reduction="none")
    return (per_el * mask_f).sum() / count.clamp_min(1.0)


# Pure-positive stats where a free delta > 0 can never causally reduce value
# (at worst marginal gain = 0, e.g. capped dodge or off-type damage).
# Deliberately excludes stat_range (melee swing travel-time tradeoff).
# Tuple layout: (core_stat_idx, scale, delta_raw, mode)
MONO_POSITIVE_SPECS: tuple[tuple[int, float, float, str], ...] = (
    (0, 100.0, 3.0, "max_hp"),      # stat_max_hp +3
    (1, 20.0, 2.0, "sustain"),      # stat_hp_regen +2
    (2, 20.0, 1.0, "sustain"),      # stat_lifesteal +1
    (3, 100.0, 5.0, "damage"),      # stat_damage +5%
    (4, 100.0, 2.0, "raw"),         # stat_melee_damage +2
    (5, 100.0, 2.0, "raw"),         # stat_ranged_damage +2
    (6, 100.0, 1.0, "raw"),         # stat_elemental_damage +1
    (7, 100.0, 5.0, "as"),          # stat_attack_speed +5%
    (8, 100.0, 3.0, "crit"),        # stat_crit_chance +3%
    (9, 100.0, 2.0, "raw"),         # stat_engineering +2
    (11, 50.0, 1.0, "armor"),       # stat_armor +1
    (12, 100.0, 3.0, "dodge"),      # stat_dodge +3%
    (13, 100.0, 3.0, "raw"),        # stat_speed +3
    (14, 100.0, 5.0, "raw"),        # stat_luck +5
    (15, 100.0, 5.0, "raw"),        # stat_harvesting +5
)


def perturb_stats_vec_positive(
    stats_vec: torch.Tensor,
    spec_indices: torch.Tensor,
) -> torch.Tensor:
    """Apply exact vectorized free-stat perturbations onto encoded ``stats_vec``.

    Mirrors ``features._stats_vector`` for core + derived features so the
    monotonicity hinge regularizer matches real afterstate geometry.
    """
    orig_dtype = stats_vec.dtype
    sv = stats_vec.float().clone()
    bsz = sv.shape[0]
    row_arange = torch.arange(bsz, device=sv.device)

    for s_idx, (col, scale, delta, mode) in enumerate(MONO_POSITIVE_SPECS):
        mask = spec_indices == s_idx
        if not bool(mask.any()):
            continue
        rows = row_arange[mask]
        old_raw = sv[rows, col] * scale
        new_raw = old_raw + delta
        sv[rows, col] = (new_raw / scale).clamp(-2.0, 4.0)

        if mode == "armor":
            old_mit = torch.where(
                old_raw > 0.0, (old_raw / (old_raw + ARMOR_K)).clamp(max=0.85), torch.zeros_like(old_raw)
            )
            new_mit = torch.where(
                new_raw > 0.0, (new_raw / (new_raw + ARMOR_K)).clamp(max=0.85), torch.zeros_like(new_raw)
            )
            sv[rows, 21] = new_mit
            ratio = ((1.0 - old_mit) / (1.0 - new_mit).clamp_min(1e-3)).clamp_min(1.0)
            sv[rows, 20] = (sv[rows, 20] * ratio).clamp(0.0, 4.0)
        elif mode == "dodge":
            old_d = (old_raw.clamp_min(0.0) / 100.0).clamp(0.0, DODGE_CAP)
            new_d = (new_raw.clamp_min(0.0) / 100.0).clamp(0.0, DODGE_CAP)
            sv[rows, 22] = new_d
            sv[rows, 23] = ((DODGE_CAP - new_d) / DODGE_CAP).clamp(0.0, 1.0)
            ratio = ((1.0 - old_d) / (1.0 - new_d).clamp_min(1e-3)).clamp_min(1.0)
            sv[rows, 20] = (sv[rows, 20] * ratio).clamp(0.0, 4.0)
        elif mode == "max_hp":
            old_hp = (old_raw + 1.0).clamp_min(1.0)
            new_hp = (new_raw + 1.0).clamp_min(1.0)
            ratio = (new_hp / old_hp).clamp_min(1.0)
            sv[rows, 20] = (sv[rows, 20] * ratio).clamp(0.0, 4.0)
        elif mode == "damage":
            old_m = (1.0 + old_raw / 100.0).clamp_min(0.05)
            new_m = (1.0 + new_raw / 100.0).clamp_min(0.05)
            sv[rows, 29] = new_m
            ratio = (new_m / old_m).clamp_min(1.0)
            sv[rows, 24:29] = (sv[rows, 24:29] * ratio.unsqueeze(-1)).clamp(0.0, 6.0)
        elif mode == "as":
            old_m = (1.0 + old_raw / 100.0).clamp_min(0.2)
            new_m = (1.0 + new_raw / 100.0).clamp_min(0.2)
            sv[rows, 30] = new_m
            ratio = (new_m / old_m).clamp_min(1.0)
            sv[rows, 24:29] = (sv[rows, 24:29] * ratio.unsqueeze(-1)).clamp(0.0, 6.0)
        elif mode == "crit":
            old_m = 1.0 + (old_raw / 100.0).clamp(0.0, 1.0)
            new_m = 1.0 + (new_raw / 100.0).clamp(0.0, 1.0)
            sv[rows, 31] = new_m
            ratio = (new_m / old_m).clamp_min(1.0)
            sv[rows, 24:29] = (sv[rows, 24:29] * ratio.unsqueeze(-1)).clamp(0.0, 6.0)
        elif mode == "sustain":
            regen_v = sv[rows, 1] * 20.0
            ls_v = sv[rows, 2] * 20.0
            sv[rows, 35] = ((regen_v + ls_v) / 20.0).clamp(0.0, 4.0)

    return sv.to(dtype=orig_dtype)


def compute_iql_loss(
    model: BuildRLNet,
    target_model: BuildRLNet,
    batch: Mapping[str, Any],
    *,
    tau: float = 0.70,
    gamma: float = 0.96,
    return_scale: float = 40.0,
    return_tensor_metrics: bool = False,
    train_upgrade_reroll_head: bool = False,
    mono_weight: float = 0.0,
    mono_samples: int = 64,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Compute IQL + AWAC-weighted ranking loss for one RL batch."""
    zero = model.v_head.weight.sum() * 0.0
    out_s = model(batch["state_before"])
    out_a = model(batch["afterstate"])

    r_scaled = batch["wave_reward"].to(dtype=out_s["v"].dtype) / float(return_scale)
    mc_scaled = batch["mc_return"].to(dtype=out_s["v"].dtype) / float(return_scale)
    done = batch["done"].bool()
    action_type = batch["action_type"].long()
    meta_feats = batch["meta_feats"].to(dtype=out_s["v"].dtype)
    lock_feats = batch.get("lock_feats")
    if lock_feats is None:
        lock_feats = torch.zeros(
            (out_s["state_h"].shape[0], LOCK_FEAT_DIM),
            dtype=out_s["state_h"].dtype,
            device=out_s["state_h"].device,
        )
    else:
        lock_feats = lock_feats.to(
            dtype=out_s["state_h"].dtype, device=out_s["state_h"].device
        )

    with torch.no_grad():
        target_model.eval()
        t_s = target_model(batch["state_before"])
        t_a = target_model(batch["afterstate"])
        t_next = target_model(batch["next_state"])
        v_next = torch.where(done, torch.zeros_like(mc_scaled), t_next["v"])
        td_target = r_scaled + float(gamma) * v_next
        truncated_raw = batch.get("truncated")
        if truncated_raw is not None:
            truncated = truncated_raw.to(device=out_s["v"].device).bool()
            q_target = torch.where(truncated, td_target, 0.5 * td_target + 0.5 * mc_scaled)
        else:
            truncated = None
            q_target = 0.5 * td_target + 0.5 * mc_scaled

        q_det = torch.minimum(t_a["q1"], t_a["q2"])
        target_meta = target_model.score_meta_action(t_s["state_h"], meta_feats)
        meta_idx = _meta_index(action_type)
        target_meta_selected = target_meta.gather(1, meta_idx.unsqueeze(1)).squeeze(1)
        target_lock = target_model.score_lock_action(
            t_s["state_h"], t_a["state_h"], lock_feats
        )
        q_pred_target = torch.where(
            action_type == 0,
            q_det,
            torch.where(action_type == 5, target_lock, target_meta_selected),
        )
        q_pred_target = torch.nan_to_num(q_pred_target, nan=0.0, posinf=0.0, neginf=0.0)

    sw_raw = batch.get("sample_weight")
    if sw_raw is not None:
        sw = sw_raw.to(dtype=out_s["v"].dtype, device=out_s["v"].device).clamp_min(0.0)
        sw_norm = sw / sw.mean().clamp_min(1e-6)
    else:
        sw = None
        sw_norm = None

    # Value expectile loss.
    # Exclude single-head upgrade_reroll (action_type == 3) from the tau=0.70
    # expectile target to break the v <-> meta_q[:, 2] positive feedback loop.
    v_per = expectile_loss(q_pred_target.detach() - out_s["v"], tau=tau)
    v_mask = (action_type != 3).to(dtype=out_s["v"].dtype)
    if sw_norm is not None:
        v_w = v_mask * sw_norm
        v_loss = (v_per * v_w).sum() / v_w.sum().clamp_min(1.0)
    else:
        v_loss = (v_per * v_mask).sum() / v_mask.sum().clamp_min(1.0)

    # Twin Q loss (only actual state-transition purchases/picks/crate).
    after_mask = action_type == 0
    q_loss = _masked_smooth_l1(out_a["q1"], q_target, after_mask, sw) + _masked_smooth_l1(
        out_a["q2"], q_target, after_mask, sw
    )

    # Meta-action Q losses normalized per head so dominant shop_reroll counts
    # cannot starve shop_go or destabilize sparse upgrade_reroll gradients.
    meta_q = model.score_meta_action(out_s["state_h"], meta_feats)
    selected = meta_q.gather(1, meta_idx.unsqueeze(1)).squeeze(1)

    def _head_smooth_l1(act_id: int, min_denom: float = 1.0, target_override: torch.Tensor | None = None) -> torch.Tensor:
        m = (action_type == act_id).to(dtype=selected.dtype)
        if sw is not None:
            m = m * sw.to(dtype=selected.dtype).clamp_min(0.0)
        tgt = q_target if target_override is None else target_override
        per_el = F.smooth_l1_loss(selected, tgt, reduction="none")
        return (per_el * m).sum() / m.sum().clamp_min(min_denom)

    # Train upgrade_reroll (action_type == 3) ONLY when explicitly requested.
    # By default it is calibrated post-round via scripts/fit_upgrade_reroll_dr.py
    # in zero-bias empirical-pool local_bellman mode so high-variance full-episode
    # MC targets cannot inject survivor bias back into meta_mlp[-1] row 2.
    if train_upgrade_reroll_head:
        q_paid_online = (0.5 * (out_a["q1"] + out_a["q2"])).detach()
        up_rr_adv_target = q_target - q_paid_online
        meta_loss = (
            _head_smooth_l1(1, 1.0)
            + _head_smooth_l1(2, 1.0)
            + _head_smooth_l1(3, 16.0, target_override=up_rr_adv_target)
        ) / 3.0
    else:
        meta_loss = (_head_smooth_l1(1, 1.0) + _head_smooth_l1(2, 1.0)) / 2.0

    hex_mask = action_type == 4
    adv_target = q_target - out_s["v"].detach()
    meta_loss = meta_loss + _masked_smooth_l1(meta_q[:, 3], adv_target, hex_mask, sw)

    lock_mask = action_type == 5
    lock_q = model.score_lock_action(out_s["state_h"], out_a["state_h"], lock_feats)
    meta_loss = meta_loss + _masked_smooth_l1(lock_q, q_target, lock_mask, sw)

    # Advantage-weighted candidate ranking loss (AWAC-style).
    # Only forward/backward real active candidate slots (cand_mask > 0.5 on rows
    # with >=2 candidates); skipping padding slots is mathematically identical
    # and cuts candidate Transformer compute & VRAM by ~65-80%.
    rank_loss = zero
    cand_states = batch.get("cand_states")
    cand_mask = batch.get("cand_mask")
    if isinstance(cand_states, Mapping) and cand_mask is not None:
        bsz, k = cand_mask.shape
        if k > 0:
            valid_rows = (cand_mask.sum(dim=1) >= 2.0) & (batch["cand_pos"] >= 0)
            mask_bool = cand_mask > 0.5
            active_mask = mask_bool & valid_rows.unsqueeze(1)
            active_idx = torch.nonzero(active_mask.reshape(-1), as_tuple=False).squeeze(1)
            if active_idx.numel() > 0:
                sub_flat = {
                    name: tensor.reshape(bsz * k, *tensor.shape[2:]).index_select(0, active_idx)
                    for name, tensor in cand_states.items()
                }
                sub_q = model(sub_flat)["q_min"]
                cand_out_flat = torch.zeros(
                    (bsz * k,), dtype=sub_q.dtype, device=sub_q.device
                )
                cand_out_flat.index_copy_(0, active_idx, sub_q)
                cand_out = cand_out_flat.reshape(bsz, k)
                scale_ratio = float(return_scale) / 10.0
                logits = (cand_out * scale_ratio).masked_fill(~mask_bool, -1e9)
                log_probs = F.log_softmax(logits, dim=1)
                pos = batch["cand_pos"].clamp(0, max(0, k - 1)).long()
                chosen_logp = log_probs.gather(1, pos.unsqueeze(1)).squeeze(1)
                adv_weight = torch.exp(
                    torch.clamp(
                        (q_target - out_s["v"].detach()) * (2.0 * scale_ratio), -3.0, 3.0
                    )
                )
                if sw is not None:
                    adv_weight = adv_weight * sw
                weights = torch.where(
                    valid_rows, adv_weight, torch.zeros_like(adv_weight)
                )
                has_valid = valid_rows.any().to(dtype=weights.dtype)
                denom = weights.sum().clamp_min(1e-6)
                rank_loss = (-(weights * chosen_logp).sum() / denom) * has_valid

    # Auxiliary survival / remaining-waves losses.
    aux_loss = zero
    next_survive = batch.get("next_survive")
    if next_survive is not None:
        bce_per = F.binary_cross_entropy_with_logits(
            out_s["next_survive_logit"],
            next_survive.to(dtype=out_s["next_survive_logit"].dtype).clamp(0.0, 1.0),
            reduction="none",
        )
        aux_loss = aux_loss + 0.2 * ((bce_per * sw_norm).mean() if sw_norm is not None else bce_per.mean())
    rem_target = batch.get("rem_waves")
    if rem_target is not None:
        rem_per = F.smooth_l1_loss(
            out_s["rem_waves"],
            rem_target.to(dtype=out_s["rem_waves"].dtype).clamp_min(0.0),
            reduction="none",
        )
        if truncated is not None:
            rem_mask = (~truncated).to(dtype=rem_per.dtype)
            if sw_norm is not None:
                rem_w = rem_mask * sw_norm
                aux_loss = aux_loss + 0.05 * ((rem_per * rem_w).sum() / rem_w.sum().clamp_min(1.0))
            else:
                aux_loss = aux_loss + 0.05 * ((rem_per * rem_mask).sum() / rem_mask.sum().clamp_min(1.0))
        else:
            aux_loss = aux_loss + 0.05 * ((rem_per * sw_norm).mean() if sw_norm is not None else rem_per.mean())

    # Counterfactual monotonicity hinge regularizer (train-only, stop-grad baseline):
    # penalizes only negative marginal value Q(s + free_positive_stat) < Q(s),
    # never prescribing stat rankings or forbidding diminishing returns / zero gain.
    mono_loss = zero
    if float(mono_weight) > 0.0 and model.training:
        sb = batch["state_before"]
        bsz_m = int(out_s["q1"].shape[0])
        k_m = min(bsz_m, max(1, int(mono_samples)))
        sub_idx = torch.randperm(bsz_m, device=out_s["q1"].device)[:k_m]
        spec_idx = torch.randint(
            0, len(MONO_POSITIVE_SPECS), (k_m,), device=out_s["q1"].device
        )
        sub_sb = {name: t.index_select(0, sub_idx) for name, t in sb.items()}
        pert_batch = {
            name: (
                perturb_stats_vec_positive(t, spec_idx) if name == "stats_vec" else t
            )
            for name, t in sub_sb.items()
        }
        # Disable dropout (keeping autograd enabled) so q_base - q_plus measures
        # the true counterfactual slope rather than two independent dropout masks.
        was_training = model.training
        model.eval()
        try:
            with torch.no_grad():
                out_base_clean = model(sub_sb)
                q_base = 0.5 * (out_base_clean["q1"] + out_base_clean["q2"])
            out_plus = model(pert_batch)
            q_plus = 0.5 * (out_plus["q1"] + out_plus["q2"])
        finally:
            model.train(was_training)
        mono_loss = F.relu(q_base - q_plus).mean()

    total = v_loss + q_loss + meta_loss + 0.5 * rank_loss + aux_loss + float(mono_weight) * mono_loss
    total = torch.nan_to_num(total, nan=0.0, posinf=0.0, neginf=0.0)

    if return_tensor_metrics:
        return total, {
            "loss": total.detach(),
            "v_loss": v_loss.detach(),
            "q_loss": q_loss.detach(),
            "meta_loss": meta_loss.detach(),
            "rank_loss": rank_loss.detach(),
            "aux_loss": aux_loss.detach(),
        }

    def _f(value: Any) -> float:
        try:
            val = float(value.detach().cpu().item())
        except Exception:
            return 0.0
        if val != val or val in (float("inf"), float("-inf")):
            return 0.0
        return val

    metrics = {
        "loss": _f(total),
        "v_loss": _f(v_loss),
        "q_loss": _f(q_loss),
        "meta_loss": _f(meta_loss),
        "rank_loss": _f(rank_loss),
        "aux_loss": _f(aux_loss),
    }
    return total, metrics


__all__ = [
    "BuildRLNet",
    "LOCK_FEAT_DIM",
    "META_FEAT_DIM",
    "compute_iql_loss",
    "expectile_loss",
]

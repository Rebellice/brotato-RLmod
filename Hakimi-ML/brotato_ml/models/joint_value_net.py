"""Joint multi-task build-value network (Brain 2) for Hakimi-ML."""

from __future__ import annotations

from typing import Any, Mapping

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..features import (
    CHAR_MECH_DIM,
    CONTEXT_DIM,
    HEXTECH_FEAT_DIM,
    ITEM_TAG_DIM,
    NUM_CHAR_BUCKETS,
    STATS_FEAT_DIM,
    WEAPON_FEAT_DIM,
)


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
    """Mean and max pool padded token sequences ``(B, T, D)`` with mask ``(B, T)``."""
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


class JointBuildValueNet(nn.Module):
    """Strongly-coupled BuildState value network.

    Encodes character/context, stats, item tags, held weapons (DeepSets), and
    held Hextech augments (set Transformer without positional encoding), then
    fuses them through cross-attention and predicts five multi-task outputs.
    """

    def __init__(
        self,
        num_augments: int,
        *,
        feat_dim: int = HEXTECH_FEAT_DIM,
        d_model: int = 128,
        char_emb_dim: int = 24,
        n_heads: int = 4,
        n_layers: int = 2,
        dim_feedforward: int | None = None,
        dropout: float = 0.0,
        w1: float = 1.0,
        w2: float = 1.0,
        w3: float = 1.0,
        w4: float = 1.0,
        w5: float = 0.25,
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
        self.vocab_size = self.num_augments + 2  # PAD=0, UNK=1, augments=2..N+1
        ff_dim = int(dim_feedforward) if dim_feedforward is not None else d_model * 2

        self.w1 = float(w1)
        self.w2 = float(w2)
        self.w3 = float(w3)
        self.w4 = float(w4)
        self.w5 = float(w5)

        # Character + wave/run context
        self.char_embedding = nn.Embedding(NUM_CHAR_BUCKETS, char_emb_dim)
        self.char_context_encoder = _mlp(
            char_emb_dim + CHAR_MECH_DIM + CONTEXT_DIM, d_model, d_model, dropout
        )
        self.stats_encoder = _mlp(STATS_FEAT_DIM, d_model, d_model, dropout)
        self.item_encoder = _mlp(ITEM_TAG_DIM, d_model, d_model, dropout)

        # Weapon DeepSets encoder
        self.weapon_encoder = _mlp(WEAPON_FEAT_DIM, d_model, d_model, dropout)
        self.weapon_pool_proj = _mlp(d_model * 2, d_model, d_model, dropout)

        # Hextech Set Encoder: id embedding + catalog feature projection -> Transformer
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

        # Character x Weapon x Hextech cross-attention fusion
        self.fusion_query_encoder = _mlp(d_model * 3, d_model, d_model, dropout)
        # Input query uses char_context + stats + weapon summary (3 * d_model);
        # item representation is folded into the query as an extra residual below.
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.cross_norm = nn.LayerNorm(d_model)
        self.fusion_mlp = _mlp(d_model * 4, d_model, d_model, dropout)

        # Shared trunk and multi-task heads
        self.trunk = _mlp(d_model, d_model, d_model, dropout)
        self.win_head = nn.Linear(d_model, 1)
        self.rem_waves_head = nn.Linear(d_model, 1)
        self.next_survive_head = nn.Linear(d_model, 1)
        self.next_dmg_head = nn.Linear(d_model, 1)
        self.next_gold_head = nn.Linear(d_model, 1)

        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def _encode_hextech(self, hextech_ids: torch.Tensor, hextech_feats: torch.Tensor, hextech_mask: torch.Tensor) -> torch.Tensor:
        ids = hextech_ids.long().clamp(0, self.vocab_size - 1)
        tokens = self.hextech_id_embedding(ids) + self.hextech_feat_proj(hextech_feats)
        valid = hextech_mask.bool()
        mask_f = valid.to(dtype=tokens.dtype).unsqueeze(-1)
        tokens = tokens * mask_f

        empty_rows = ~valid.any(dim=1)
        # Avoid fully-masked rows in MHA by disabling masking for empty rows; their
        # zero-input output is zeroed again afterwards.
        key_padding_mask = (~valid) & (~empty_rows).unsqueeze(1)
        tokens = self.hextech_transformer(tokens, src_key_padding_mask=key_padding_mask)
        return tokens * mask_f

    def forward(
        self,
        batch_or_char_idx: Mapping[str, torch.Tensor] | torch.Tensor | None = None,
        *,
        char_idx: torch.Tensor | None = None,
        char_mech: torch.Tensor | None = None,
        context_vec: torch.Tensor | None = None,
        stats_vec: torch.Tensor | None = None,
        weapon_feats: torch.Tensor | None = None,
        weapon_mask: torch.Tensor | None = None,
        hextech_ids: torch.Tensor | None = None,
        hextech_feats: torch.Tensor | None = None,
        hextech_mask: torch.Tensor | None = None,
        item_tags: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if isinstance(batch_or_char_idx, Mapping):
            batch = batch_or_char_idx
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
        elif batch_or_char_idx is not None:
            char_idx = batch_or_char_idx

        required = {
            "char_idx": char_idx,
            "char_mech": char_mech,
            "context_vec": context_vec,
            "stats_vec": stats_vec,
            "weapon_feats": weapon_feats,
            "weapon_mask": weapon_mask,
            "hextech_ids": hextech_ids,
            "hextech_feats": hextech_feats,
            "hextech_mask": hextech_mask,
            "item_tags": item_tags,
        }
        missing = [name for name, value in required.items() if value is None]
        if missing:
            raise TypeError(f"JointBuildValueNet.forward missing inputs: {', '.join(missing)}")

        assert char_idx is not None
        assert char_mech is not None
        assert context_vec is not None
        assert stats_vec is not None
        assert weapon_feats is not None
        assert weapon_mask is not None
        assert hextech_ids is not None
        assert hextech_feats is not None
        assert hextech_mask is not None
        assert item_tags is not None

        if char_idx.ndim == 0:
            char_idx = char_idx.unsqueeze(0)
            char_mech = char_mech.unsqueeze(0)
            context_vec = context_vec.unsqueeze(0)
            stats_vec = stats_vec.unsqueeze(0)
            weapon_feats = weapon_feats.unsqueeze(0)
            weapon_mask = weapon_mask.unsqueeze(0)
            hextech_ids = hextech_ids.unsqueeze(0)
            hextech_feats = hextech_feats.unsqueeze(0)
            hextech_mask = hextech_mask.unsqueeze(0)
            item_tags = item_tags.unsqueeze(0)

        char_h = self.char_embedding(char_idx.long().clamp(0, NUM_CHAR_BUCKETS - 1))
        char_context = self.char_context_encoder(
            torch.cat([char_h, char_mech, context_vec], dim=-1)
        )
        stats_h = self.stats_encoder(stats_vec)
        item_h = self.item_encoder(item_tags)

        # Weapon DeepSets: elementwise encoder + masked mean/max pooling.
        w_mask_f = weapon_mask.to(dtype=weapon_feats.dtype)
        w_tokens = self.weapon_encoder(weapon_feats) * w_mask_f.unsqueeze(-1)
        w_mean, w_max = _masked_pool(w_tokens, weapon_mask)
        weapon_summary = self.weapon_pool_proj(torch.cat([w_mean, w_max], dim=-1))

        # Hextech Set Encoder.
        h_tokens = self._encode_hextech(hextech_ids, hextech_feats, hextech_mask)
        h_mean, _ = _masked_pool(h_tokens, hextech_mask)

        # Cross-attention: queries from character/stats/weapon summary attend
        # over weapon tokens and held Hextech tokens.
        query = self.fusion_query_encoder(torch.cat([char_context, stats_h, weapon_summary], dim=-1))
        # Fold item tags into the query without changing the 3*d_model projection.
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

        fused = self.fusion_mlp(torch.cat([query, attn_out, weapon_summary, h_mean], dim=-1))
        z = self.trunk(fused)

        win_logit = self.win_head(z).squeeze(-1)
        rem_waves = 20.0 * torch.sigmoid(self.rem_waves_head(z).squeeze(-1))
        next_survive_logit = self.next_survive_head(z).squeeze(-1)
        next_dmg = F.softplus(self.next_dmg_head(z).squeeze(-1))
        next_gold = F.softplus(self.next_gold_head(z).squeeze(-1))

        return {
            "win_logit": win_logit,
            "rem_waves": rem_waves,
            "next_survive_logit": next_survive_logit,
            "next_dmg": next_dmg,
            "next_gold": next_gold,
        }

    def composite_value(
        self,
        outputs: Mapping[str, torch.Tensor],
        ehp: torch.Tensor | float,
    ) -> torch.Tensor:
        """Compute the DESIGN.md composite decision score V_psi from head outputs."""
        win = torch.sigmoid(outputs["win_logit"])
        rem = outputs["rem_waves"] / 20.0
        survive = torch.sigmoid(outputs["next_survive_logit"])
        dmg = outputs["next_dmg"]
        gold = outputs["next_gold"]

        ehp_tensor = torch.as_tensor(ehp, dtype=win.dtype, device=win.device)
        ehp_tensor = ehp_tensor.clamp_min(1.0)
        if ehp_tensor.ndim > 0 and win.ndim > 0 and ehp_tensor.shape != win.shape:
            while ehp_tensor.ndim < win.ndim:
                ehp_tensor = ehp_tensor.unsqueeze(0)

        return (
            self.w1 * win
            + self.w2 * rem
            + self.w3 * survive
            - self.w4 * (dmg / ehp_tensor)
            + self.w5 * torch.log1p(gold.clamp_min(0.0))
        )


__all__ = ["JointBuildValueNet"]

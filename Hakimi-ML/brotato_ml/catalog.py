"""Loader and lookup helpers for the Untargetable-Hextech augment catalog."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_CATALOG_PATH = Path(__file__).resolve().parent.parent / "data" / "hextech_catalog.json"


class HextechCatalog:
    """In-memory view of ``data/hextech_catalog.json``."""

    def __init__(self, data: dict[str, Any] | None = None, path: str | Path | None = None) -> None:
        if data is None:
            data = _read_catalog_file(Path(path) if path is not None else DEFAULT_CATALOG_PATH)

        self._augments: list[dict[str, Any]] = list(data.get("augments", []))
        self._id_to_idx: dict[str, int] = {str(k): int(v) for k, v in data.get("id_to_idx", {}).items()}
        self._entry_by_id: dict[str, dict[str, Any]] = {
            str(entry["id"]): entry for entry in self._augments
        }
        self.feat_dim: int = int(data.get("feat_dim", 32))
        self.feature_names: list[str] = [str(name) for name in data.get("feature_names", [])]

        if len(self.feature_names) != self.feat_dim:
            raise ValueError(
                f"Catalog feature_names length {len(self.feature_names)} != feat_dim {self.feat_dim}"
            )

        self._feats: dict[str, np.ndarray] = {}
        for entry in self._augments:
            aug_id = str(entry["id"])
            feat = np.asarray(entry.get("feat", []), dtype=np.float32)
            if feat.shape != (self.feat_dim,):
                raise ValueError(
                    f"Augment {aug_id!r} has feat shape {feat.shape}, expected ({self.feat_dim},)"
                )
            self._feats[aug_id] = feat

    @property
    def num_augments(self) -> int:
        return len(self._augments)

    @property
    def id_to_idx(self) -> dict[str, int]:
        return dict(self._id_to_idx)

    @property
    def augments(self) -> list[dict[str, Any]]:
        return list(self._augments)

    def get_idx(self, aug_id: str) -> int:
        if aug_id not in self._id_to_idx:
            raise KeyError(f"Unknown augment id: {aug_id!r}")
        return self._id_to_idx[aug_id]

    def try_get_idx(self, aug_id: str) -> int | None:
        return self._id_to_idx.get(aug_id)

    def get_feat(self, aug_id: str) -> np.ndarray:
        if aug_id not in self._feats:
            raise KeyError(f"Unknown augment id: {aug_id!r}")
        return self._feats[aug_id].copy()

    def get_feat_by_idx(self, idx: int) -> np.ndarray:
        if not 0 <= idx < len(self._augments):
            raise IndexError(f"Augment index out of range: {idx}")
        aug_id = str(self._augments[idx]["id"])
        return self._feats[aug_id].copy()

    def get_entry(self, aug_id: str) -> dict[str, Any]:
        if aug_id not in self._entry_by_id:
            raise KeyError(f"Unknown augment id: {aug_id!r}")
        return self._entry_by_id[aug_id]

    def get_entry_by_idx(self, idx: int) -> dict[str, Any]:
        if not 0 <= idx < len(self._augments):
            raise IndexError(f"Augment index out of range: {idx}")
        return self._augments[idx]


def _read_catalog_file(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(
            f"Hextech catalog not found at {path}. Run scripts/extract_hextech_catalog.py first."
        )
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_catalog(path: str | Path | None = None) -> HextechCatalog:
    """Load the catalog from JSON, defaulting to ``data/hextech_catalog.json``."""
    resolved = Path(path) if path is not None else DEFAULT_CATALOG_PATH
    return HextechCatalog(path=resolved)


__all__ = ["DEFAULT_CATALOG_PATH", "HextechCatalog", "load_catalog"]

"""``registry/pool.yaml`` loader for the pretrain-pool gate (ROADMAP C.7-C.8)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

DEFAULT_PATH = Path(__file__).resolve().parents[3] / "registry" / "pool.yaml"


class PoolConfigError(ValueError):
    """``pool.yaml`` is malformed (unknown key, wrong type, share out of range)."""


@dataclass(frozen=True)
class PoolConfig:
    allow_tiers: tuple[str, ...] = ("T0_OWN", "T1_PERMISSIVE")
    tdm_ok: tuple[str, ...] = ("none", "not-applicable")
    policy_ok_verdicts: tuple[str, ...] = ("allowed", "allowed-api")
    required_licence_fields: tuple[str, ...] = (
        "license",
        "license_url",
        "attribution",
        "tier",
        "license_verified_on",
    )
    max_source_share: float = 0.40
    max_region_share: float = 0.35
    seed: int = 0
    eval_names: tuple[str, ...] = ("val", "validation", "test", "probe")
    eval_prefixes: tuple[str, ...] = ("ood",)
    audit_min_source_rows: int = 1000
    audit_kept_share: float = 0.01  # C.5: seeded sample = this share of kept rows ...
    audit_sample_min: int = 200  # ... but at least this many ...
    audit_sample_max: int = 1000  # ... and at most this many, plus
    audit_dropped_n: int = 200  # this many dropped rows
    audit_min_precision: float = 0.95  # kept-precision acceptance
    audit_max_dropped_reef: float = 0.10  # dropped-reef-rate acceptance
    audit_max_unsure_share: float = 0.10  # more unsure than this = the sheet is inconclusive
    audit_thumb_px: int = 512
    audit_jpeg_quality: int = 80
    audit_max_file_mb: int = 100  # review pages are split into parts above this size
    privacy_fail_flags: tuple[str, ...] = ("face_identifiable",)
    ann_backends: tuple[str, ...] = ("exact", "ivf", "faiss", "hnsw")
    ann_backend: str = "ivf"  # the pool dedup/decon run uses this, not configs/dedup.yaml's default

    def is_eval_split(self, split: object) -> bool:
        name = str(split or "")
        return name in self.eval_names or any(name.startswith(p) for p in self.eval_prefixes)

    @classmethod
    def from_dict(cls, doc: dict[str, Any]) -> PoolConfig:
        known = {
            "allow_tiers",
            "tdm_ok",
            "policy_ok_verdicts",
            "required_licence_fields",
            "caps",
            "splits",
            "audit",
            "privacy",
            "dedup",
        }
        extra = sorted(set(doc) - known)
        if extra:
            raise PoolConfigError(f"unknown pool.yaml keys: {extra}")
        caps, splits = doc.get("caps", {}), doc.get("splits", {})
        base = cls()

        def tup(value: object, default: tuple[str, ...]) -> tuple[str, ...]:
            return default if value is None else tuple(str(v) for v in value)  # type: ignore[attr-defined]

        cfg = cls(
            allow_tiers=tup(doc.get("allow_tiers"), base.allow_tiers),
            tdm_ok=tup(doc.get("tdm_ok"), base.tdm_ok),
            policy_ok_verdicts=tup(doc.get("policy_ok_verdicts"), base.policy_ok_verdicts),
            required_licence_fields=tup(
                doc.get("required_licence_fields"), base.required_licence_fields
            ),
            max_source_share=float(caps.get("max_source_share", base.max_source_share)),
            max_region_share=float(caps.get("max_region_share", base.max_region_share)),
            seed=int(caps.get("seed", base.seed)),
            eval_names=tup(splits.get("eval_names"), base.eval_names),
            eval_prefixes=tup(splits.get("eval_prefixes"), base.eval_prefixes),
            **_audit_kwargs(doc.get("audit") or {}, base),
            privacy_fail_flags=tup(
                doc.get("privacy", {}).get("fail_flags"), base.privacy_fail_flags
            ),
            ann_backends=tup(doc.get("dedup", {}).get("ann_backends"), base.ann_backends),
            ann_backend=str(doc.get("dedup", {}).get("ann_backend", base.ann_backend)),
        )
        if cfg.ann_backend not in cfg.ann_backends:
            raise PoolConfigError(
                f"dedup.ann_backend {cfg.ann_backend!r} not in "
                f"ann_backends {list(cfg.ann_backends)}"
            )
        for name in ("max_source_share", "max_region_share"):
            if not 0.0 < getattr(cfg, name) <= 1.0:
                raise PoolConfigError(f"{name} must be in (0, 1], got {getattr(cfg, name)}")
        return cfg


_AUDIT_KEYS = {
    "min_source_rows": ("audit_min_source_rows", int),
    "kept_share": ("audit_kept_share", float),
    "sample_min": ("audit_sample_min", int),
    "sample_max": ("audit_sample_max", int),
    "dropped_n": ("audit_dropped_n", int),
    "min_precision": ("audit_min_precision", float),
    "max_dropped_reef": ("audit_max_dropped_reef", float),
    "max_unsure_share": ("audit_max_unsure_share", float),
    "thumb_px": ("audit_thumb_px", int),
    "jpeg_quality": ("audit_jpeg_quality", int),
    "max_file_mb": ("audit_max_file_mb", int),
}


def _audit_kwargs(audit: dict[str, Any], base: PoolConfig) -> dict[str, Any]:
    extra = sorted(set(audit) - set(_AUDIT_KEYS))
    if extra:
        raise PoolConfigError(f"unknown pool.yaml audit keys: {extra}")
    return {
        field: cast(audit[key]) if key in audit else getattr(base, field)
        for key, (field, cast) in _AUDIT_KEYS.items()
    }


def load_pool_config(path: Path | str | None = None) -> PoolConfig:
    return PoolConfig.from_dict(yaml.safe_load(Path(path or DEFAULT_PATH).read_text()) or {})

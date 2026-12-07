"""``registry/curation.yaml`` loader. Unknown keys raise; thresholds are never defaulted in code
beyond the dataclass defaults, which mirror the shipped yaml."""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml

DEFAULT_PATH = Path(__file__).resolve().parents[3] / "registry" / "curation.yaml"


class CurationConfigError(ValueError):
    """``curation.yaml`` is malformed."""


@dataclass(frozen=True)
class ThinConfig:
    grid_m: float = 2.0
    scope: str = "global"


@dataclass(frozen=True)
class CascadeConfig:
    min_side_px: int = 256
    analysis_max_side_px: int = 512
    brightness_min: float = 25.0
    brightness_max: float = 235.0
    clip_fraction_max: float = 0.25
    blur_laplacian_var_min: float = 20.0
    empty_gray_std_min: float = 3.0
    empty_top_level_share_max: float = 0.98


@dataclass(frozen=True)
class Profile:
    source_id: str
    id_col: str
    session_regex: str
    path_col: str | None = None
    doi_col: str | None = None
    lat_col: str | None = None
    lon_col: str | None = None
    depth_col: str | None = None
    sharpness_col: str | None = None
    exclude_platforms: tuple[str, ...] = ()
    depth_range_m: tuple[float, float] | None = None
    no_gps: str = "keep"


@dataclass(frozen=True)
class TemporalThin:
    """Per-source rule for fixed cameras without GPS (see ``thin_temporal``)."""

    min_interval_min: float
    mode: str = "temporal"
    key: str = "camera"


@dataclass(frozen=True)
class CurationConfig:
    seed: int = 0
    thin: ThinConfig = field(default_factory=ThinConfig)
    cascade: CascadeConfig = field(default_factory=CascadeConfig)
    region_map: dict[str, str] = field(default_factory=dict)
    unknown_region: str = "other"
    profiles: dict[str, Profile] = field(default_factory=dict)
    pool_thin: dict[str, TemporalThin] = field(default_factory=dict)

    def profile(self, name: str) -> Profile:
        if name not in self.profiles:
            raise CurationConfigError(f"unknown profile {name!r}; have {sorted(self.profiles)}")
        return self.profiles[name]


def _build(cls: type, raw: Any, where: str) -> Any:
    if not isinstance(raw, dict):
        raise CurationConfigError(f"{where}: expected a mapping")
    names = {f.name for f in fields(cls)}
    unknown = set(raw) - names
    if unknown:
        raise CurationConfigError(f"{where}: unknown key(s) {sorted(unknown)}")
    return cls(**raw)


def from_dict(raw: dict[str, Any]) -> CurationConfig:
    allowed = {"seed", "thin", "cascade", "region_map", "unknown_region", "profiles", "pool_thin"}
    if set(raw) - allowed:
        raise CurationConfigError(f"unknown top-level key(s) {sorted(set(raw) - allowed)}")
    thin = _build(ThinConfig, raw.get("thin", {}), "thin")
    if thin.grid_m <= 0 or thin.scope not in ("session", "global"):
        raise CurationConfigError("thin: grid_m must be > 0 and scope session|global")
    profiles = {}
    for name, p in (raw.get("profiles") or {}).items():
        p = dict(p)
        for key in ("exclude_platforms", "depth_range_m"):
            if p.get(key) is not None:
                p[key] = tuple(p[key])
        prof = _build(Profile, p, f"profiles.{name}")
        if prof.no_gps not in ("keep", "exclude"):
            raise CurationConfigError(f"profiles.{name}: no_gps must be keep|exclude")
        profiles[name] = prof
    pool_thin = {}
    for src, rule in (raw.get("pool_thin") or {}).items():
        rule = rule.get("thin", rule) if isinstance(rule, dict) else rule
        t = _build(TemporalThin, rule, f"pool_thin.{src}")
        if t.mode != "temporal" or t.key != "camera" or t.min_interval_min <= 0:
            raise CurationConfigError(
                f"pool_thin.{src}: need mode temporal, key camera, min_interval_min > 0"
            )
        pool_thin[str(src)] = t
    return CurationConfig(
        seed=int(raw.get("seed", 0)),
        thin=thin,
        cascade=_build(CascadeConfig, raw.get("cascade", {}), "cascade"),
        region_map={str(k): str(v) for k, v in (raw.get("region_map") or {}).items()},
        unknown_region=str(raw.get("unknown_region", "other")),
        profiles=profiles,
        pool_thin=pool_thin,
    )


def load_curation_config(path: Path | None = None) -> CurationConfig:
    p = Path(path) if path else DEFAULT_PATH
    return from_dict(yaml.safe_load(p.read_text()) or {})

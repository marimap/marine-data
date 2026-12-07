"""``registry/harvest.yaml`` loader and the ``harvest:`` ingest-spec block validator."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

DEFAULT_PATH = Path(__file__).resolve().parents[3] / "registry" / "harvest.yaml"
SPEC_KEYS = frozenset(
    {
        "rate_limit_rps",
        "policy_hosts",
        "on_tdm_reserved",
        "tier",
        "policy_file",
        "route",  # D11: documented-api
        "api_hosts",
        "evidence_url",
    }
)
ON_RESERVED = ("block-source",)


@dataclass(frozen=True)
class HarvestConfig:
    ua_token: str = "marinedata"
    default_rps: float = 1.0
    burst: int = 1
    fetch_timeout_s: float = 20.0
    max_policy_bytes: int = 524288
    api_route_max_rps: float = 1.0  # D11: ceiling for hosts reached through a documented API
    # Per-host ceiling overrides {host: {max_rps, note}}: an approval and its source.
    api_route_host_max_rps: dict[str, Any] = field(default_factory=dict)
    d8_block_licensed_on_reserved: bool = True
    ai_crawlers: tuple[str, ...] = ()
    x_robots_reserve_tokens: tuple[str, ...] = ("noai", "noimageai", "notrain")


def load_config(path: Path | None = None) -> HarvestConfig:
    raw: dict[str, Any] = yaml.safe_load((path or DEFAULT_PATH).read_text()) or {}
    known = set(HarvestConfig.__dataclass_fields__)
    unknown = sorted(set(raw) - known)
    if unknown:
        raise ValueError(f"harvest config: unknown keys {unknown}")
    for key in ("ai_crawlers", "x_robots_reserve_tokens"):
        if key in raw:
            raw[key] = tuple(str(v) for v in raw[key])
    over = raw.get("api_route_host_max_rps") or {}
    for host, v in over.items():
        if not isinstance(v, dict) or set(v) != {"max_rps", "note"} or float(v["max_rps"]) <= 0:
            raise ValueError(f"api_route_host_max_rps[{host}] needs exactly max_rps (>0) and note")
    raw["api_route_host_max_rps"] = {str(h).lower(): dict(v) for h, v in over.items()}
    return HarvestConfig(**raw)


def validate_spec_block(block: dict[str, Any]) -> list[str]:
    """Problems with an ingest spec's ``harvest:`` block (empty list = ok)."""
    problems: list[str] = []
    unknown = sorted(set(block) - SPEC_KEYS)
    if unknown:
        problems.append(f"unknown harvest keys {unknown}")
    rps = block.get("rate_limit_rps")
    if rps is not None and (not isinstance(rps, (int, float)) or rps <= 0):
        problems.append("harvest.rate_limit_rps must be a positive number")
    hosts = block.get("policy_hosts", [])
    if not isinstance(hosts, list) or not all(isinstance(h, str) and h for h in hosts):
        problems.append("harvest.policy_hosts must be a list of host names")
    if block.get("on_tdm_reserved", ON_RESERVED[0]) not in ON_RESERVED:
        problems.append(f"harvest.on_tdm_reserved must be one of {ON_RESERVED}")
    if "route" in block:
        from .api_route import route_from_harvest

        cfg = load_config()
        try:
            route_from_harvest(block, cfg.api_route_max_rps, cfg.api_route_host_max_rps)
        except ValueError as exc:
            problems.append(str(exc))
    return problems

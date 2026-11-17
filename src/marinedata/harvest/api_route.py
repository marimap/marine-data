"""D11 (2026-11-13): the ``documented-api`` route.

A spec's ``harvest:`` block may declare ``route: documented-api`` with ``api_hosts`` and an
``evidence_url`` (the provider's API documentation). For those hosts only, a robots Disallow
or an unreadable robots.txt / tdmrep.json (WAF challenge, 403) is not a bar: the verdict is
``allowed-api`` and carries the evidence URL. Every reservation signal (Content-Signal
ai-train=no, AI-crawler blocks, TDMRep, tdm/X-Robots headers or meta) still gives
``reserved`` (D8), and hosts outside ``api_hosts`` keep the normal
rules. The rate stays within ``api_route_max_rps`` (1 req/s) unless a host has an explicit
``api_route_host_max_rps`` override in registry/harvest.yaml (a recorded approval).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

ROUTE_NAME = "documented-api"
RATE_CAP_RPS = 1.0  # default; registry/harvest.yaml `api_route_max_rps` overrides


@dataclass(frozen=True)
class ApiRoute:
    hosts: frozenset[str]
    evidence_url: str

    def covers(self, host: str) -> bool:
        return host.lower() in self.hosts


def route_from_harvest(
    harvest: Mapping[str, Any] | None,
    max_rps: float = RATE_CAP_RPS,
    host_max_rps: Mapping[str, Any] | None = None,
) -> ApiRoute | None:
    """The route declared by a spec's ``harvest:`` block, or None. Malformed -> ValueError."""
    h = harvest or {}
    route = h.get("route")
    if route is None:
        return None
    if route != ROUTE_NAME:
        raise ValueError(f"harvest.route must be {ROUTE_NAME!r}, got {route!r}")
    hosts = h.get("api_hosts")
    evidence = h.get("evidence_url")
    if not hosts or not isinstance(hosts, (list, tuple)):
        raise ValueError("harvest.route documented-api needs a non-empty api_hosts list")
    if not isinstance(evidence, str) or not evidence.startswith(("http://", "https://")):
        raise ValueError("harvest.route documented-api needs an http(s) evidence_url")
    api_hosts = frozenset(str(x).lower() for x in hosts)
    rps = h.get("rate_limit_rps")
    if rps is not None:
        # Per-host ceiling overrides (registry/harvest.yaml `api_route_host_max_rps`) raise the
        # ceiling for those hosts only; every host of the route must carry one that covers rps.
        over = {str(k).lower(): float(v["max_rps"]) for k, v in (host_max_rps or {}).items()}
        ceiling = min(over.get(x, max_rps) for x in api_hosts)
        if float(rps) > ceiling:
            raise ValueError(f"documented-api route allows at most {ceiling:g} req/s")
    return ApiRoute(api_hosts, evidence)

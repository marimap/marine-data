"""Ingest-side enforcement: a spec with a ``harvest:`` block may only download from hosts with a
policy row; refused hosts raise before any byte is fetched, and the rate limiter is hooked into
:func:`marinedata.adapters._http.open_url`."""

from __future__ import annotations

import json
import urllib.parse
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from ..adapters import _http
from .api_route import route_from_harvest
from .config import HarvestConfig, load_config
from .policy import (
    LICENSED,
    TDM_ONLY,
    HarvestRefused,
    PolicyMissing,
    decide,
    load_rows,
    observe_headers,
    refusals_for,
    save_rows,
)
from .ratelimit import HostRateLimiter

POLICY_FILE = "harvest-policy.json"
REFUSALS_FILE = "harvest-refusals.json"


def spec_tier(spec: Any) -> str:
    """``harvest.tier`` if set; else ``licensed`` for access class open, else T4 (fail-closed)."""
    explicit = (spec.harvest or {}).get("tier")
    if explicit:
        return str(explicit)
    return LICENSED if spec.access_class == "open" else TDM_ONLY


def item_hosts(spec: Any, items: Iterable[Any]) -> set[str]:
    hosts = set((spec.harvest or {}).get("policy_hosts", []))
    for it in items:
        for url in (it.url, *getattr(it, "parts", ())):
            host = urllib.parse.urlsplit(url).hostname
            if host:
                hosts.add(host.lower())
    return hosts


def policy_path(spec: Any, work: Path) -> Path:
    name = (spec.harvest or {}).get("policy_file")
    return Path(name) if name else work / POLICY_FILE


def install_for_spec(
    spec: Any,
    work: Path,
    items: Iterable[Any],
    *,
    dry_run: bool = False,
    cfg: HarvestConfig | None = None,
) -> None:
    """Raise :class:`PolicyMissing` / :class:`HarvestRefused`, else hook the limiter in.

    A spec without ``harvest:`` clears the hooks (specs run one after another in-process).
    A dry run lists only (no download), so it is not blocked.
    """
    _http.set_harvest_hooks(None, None)
    if not spec.harvest or dry_run:
        return
    cfg = cfg or load_config()
    path = policy_path(spec, work)
    rows = load_rows(path) if path.exists() else {}
    hosts = item_hosts(spec, items)
    try:
        refusals = refusals_for(hosts, rows, spec_tier(spec), cfg)
    except PolicyMissing as exc:
        raise PolicyMissing(f"{spec.id}: {exc}") from exc
    if refusals:
        out = work / REFUSALS_FILE
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps([r.__dict__ for r in refusals], indent=2, sort_keys=True) + "\n")
        raise HarvestRefused(refusals)
    route_from_harvest(
        spec.harvest, cfg.api_route_max_rps, cfg.api_route_host_max_rps
    )  # D11: validates the documented-api block (rate <= ceiling, 1 req/s unless overridden)
    rps = float(spec.harvest.get("rate_limit_rps") or cfg.default_rps)
    limiter = HostRateLimiter(
        rps,
        burst=cfg.burst,
        crawl_delays={h: r.crawl_delay for h, r in rows.items() if r.crawl_delay},
    )

    live = dict(rows)  # mutated by the observer when a response header reserves a host

    def guard(host: str) -> None:
        h = host.lower()
        if h not in live:
            raise PolicyMissing(f"{spec.id}: no harvest policy row for {host}")
        refusal = decide(live[h], spec_tier(spec), cfg)
        if refusal is not None:
            raise HarvestRefused([refusal])

    def observer(host: str, headers: dict[str, str]) -> None:
        h = host.lower()
        row = live.get(h)
        if row is None:
            return
        new = observe_headers(row, headers, cfg)
        if new is row:
            return
        live[h] = new
        save_rows(path, [new])
        refusal = decide(new, spec_tier(spec), cfg)
        if refusal is not None:
            raise HarvestRefused([refusal])

    _http.set_harvest_hooks(guard, limiter, observer)

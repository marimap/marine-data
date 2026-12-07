"""``marinedata harvest policy <host|spec>`` — fetch, print and store per-host policy rows."""

from __future__ import annotations

import argparse
import urllib.parse
from pathlib import Path
from typing import Any

from .api_route import ROUTE_NAME, ApiRoute, route_from_harvest
from .config import load_config
from .policy import (
    ALLOWED,
    ALLOWED_API,
    Fetcher,
    PolicyRow,
    evaluate_host,
    save_rows,
    urllib_fetcher,
)


def _urls(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value] if value.startswith(("http://", "https://")) else []
    if isinstance(value, dict):
        return [u for v in value.values() for u in _urls(v)]
    if isinstance(value, (list, tuple)):
        return [u for v in value for u in _urls(v)]
    return []


def hosts_of(target: str) -> list[str]:
    """A bare host, or a spec yaml: ``harvest.policy_hosts`` plus hosts of URLs in ``params``."""
    path = Path(target)
    if path.suffix not in (".yaml", ".yml"):
        return [target.lower()]
    from ..ingest_source import IngestSpec

    spec = IngestSpec.load(path)
    hosts = set((spec.harvest or {}).get("policy_hosts", []))
    hosts.update(str(h).lower() for h in (spec.harvest or {}).get("api_hosts", []))
    hosts.update(h.lower() for u in _urls(spec.params) if (h := urllib.parse.urlsplit(u).hostname))
    return sorted(hosts)


def format_row(row: PolicyRow) -> str:
    sig = ",".join(f"{k}={v}" for k, v in sorted(row.content_signal.items())) or "-"
    delay = "-" if row.crawl_delay is None else f"{row.crawl_delay:g}"
    why = "; ".join(row.reasons + row.notes) or "-"
    line = f"{row.host}\t{row.verdict}\tcrawl-delay={delay}\tcontent-signal={sig}\t{why}"
    return f"{line}\tevidence={row.evidence_url}" if row.evidence_url else line


def route_of(args: argparse.Namespace) -> ApiRoute | None:
    """The D11 route: a spec's ``harvest:`` block, or ``--route``/``--evidence-url`` on a host."""
    path = Path(args.target)
    if path.suffix in (".yaml", ".yml"):
        from ..ingest_source import IngestSpec

        cfg = load_config()
        return route_from_harvest(
            IngestSpec.load(path).harvest, cfg.api_route_max_rps, cfg.api_route_host_max_rps
        )
    if not getattr(args, "route", None):
        return None
    return route_from_harvest(
        {
            "route": args.route,
            "api_hosts": [args.target.lower()],
            "evidence_url": getattr(args, "evidence_url", None),
        }
    )


def run_policy(args: argparse.Namespace, fetch: Fetcher | None = None) -> int:
    cfg = load_config()
    fetch = fetch or urllib_fetcher(cfg)
    hosts = hosts_of(args.target)
    if not hosts:
        print(f"no hosts found in {args.target}; set harvest.policy_hosts")
        return 2
    api = route_of(args)
    rows = [evaluate_host(h, fetch, cfg, api=api) for h in hosts]
    for row in rows:
        print(format_row(row))
    if args.out:
        save_rows(Path(args.out), rows)
    return 0 if all(r.verdict in (ALLOWED, ALLOWED_API) for r in rows) else 1


def add_harvest_subparser(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("harvest", help="Harvest policy checks (robots, Content-Signal, TDMRep)")
    hsub = p.add_subparsers(dest="harvest_command", required=True)
    q = hsub.add_parser("policy", help="Policy row per host; exit 1 if any is reserved/unknown")
    q.add_argument("target", help="A host name, or an ingest spec .yaml")
    q.add_argument("--route", choices=[ROUTE_NAME], help="D11: host is reached via its API")
    q.add_argument("--evidence-url", help="API documentation page (required with --route)")
    q.add_argument("--out", help="Write/merge rows into this harvest-policy.json")
    q.set_defaults(func=run_policy)

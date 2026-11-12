"""``marinedata harvest policy <host|spec>`` — fetch, print and store per-host policy rows."""

from __future__ import annotations

import argparse
import urllib.parse
from pathlib import Path
from typing import Any

from .config import load_config
from .policy import ALLOWED, Fetcher, PolicyRow, evaluate_host, save_rows, urllib_fetcher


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
    hosts.update(h.lower() for u in _urls(spec.params) if (h := urllib.parse.urlsplit(u).hostname))
    return sorted(hosts)


def format_row(row: PolicyRow) -> str:
    sig = ",".join(f"{k}={v}" for k, v in sorted(row.content_signal.items())) or "-"
    delay = "-" if row.crawl_delay is None else f"{row.crawl_delay:g}"
    why = "; ".join(row.reasons) or "-"
    return f"{row.host}\t{row.verdict}\tcrawl-delay={delay}\tcontent-signal={sig}\t{why}"


def run_policy(args: argparse.Namespace, fetch: Fetcher | None = None) -> int:
    cfg = load_config()
    fetch = fetch or urllib_fetcher(cfg)
    hosts = hosts_of(args.target)
    if not hosts:
        print(f"no hosts found in {args.target}; set harvest.policy_hosts")
        return 2
    rows = [evaluate_host(h, fetch, cfg) for h in hosts]
    for row in rows:
        print(format_row(row))
    if args.out:
        save_rows(Path(args.out), rows)
    return 0 if all(r.verdict == ALLOWED for r in rows) else 1


def add_harvest_subparser(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("harvest", help="Harvest policy checks (robots, Content-Signal, TDMRep)")
    hsub = p.add_subparsers(dest="harvest_command", required=True)
    q = hsub.add_parser("policy", help="Policy row per host; exit 1 if any is reserved/unknown")
    q.add_argument("target", help="A host name, or an ingest spec .yaml")
    q.add_argument("--out", help="Write/merge rows into this harvest-policy.json")
    q.set_defaults(func=run_policy)

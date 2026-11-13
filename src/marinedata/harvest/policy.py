"""Per-host harvest policy: robots.txt, Content-Signal, TDMRep, headers -> allowed|reserved|unknown.

Fail-closed (ROADMAP C.3): a fetch failure is ``unknown``, never ``allowed``; a machine-readable
reservation is ``reserved``. Rows are written as JSON next to the ingest manifest.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import re
import urllib.error
import urllib.request
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

from ..checksums import DOWNLOAD_USER_AGENT
from . import robots as rb
from .api_route import ApiRoute
from .config import HarvestConfig, load_config

ALLOWED, RESERVED, UNKNOWN = "allowed", "reserved", "unknown"
ALLOWED_API = "allowed-api"  # D11: documented-API route past a robots Disallow / unreadable robots
TDM_ONLY = "T4_TDM_ONLY"
LICENSED = "licensed"


@dataclass(frozen=True)
class FetchResult:
    status: int
    headers: dict[str, str] = field(default_factory=dict)  # lower-cased names
    body: bytes = b""


Fetcher = Callable[[str], FetchResult]


class PolicyMissing(RuntimeError):
    """The spec would download from a host that has no policy row."""


class HarvestRefused(RuntimeError):
    """Items refused before download because of a host's policy (rows recorded)."""

    def __init__(self, refusals: list[Refusal]) -> None:
        super().__init__("; ".join(f"{r.host} [{r.tier}]: {r.reason}" for r in refusals))
        self.refusals = refusals


@dataclass(frozen=True)
class PolicyRow:
    host: str
    fetched_at: str
    verdict: str
    reasons: tuple[str, ...] = ()
    robots_status: int | None = None
    robots_sha256: str | None = None
    ua_group: tuple[str, ...] | None = None
    disallow: tuple[str, ...] = ()
    allow: tuple[str, ...] = ()
    crawl_delay: float | None = None
    content_signal: dict[str, str] = field(default_factory=dict)
    ai_crawler_blocks: tuple[str, ...] = ()
    tdmrep_reserved: bool | None = None
    tdmrep_policy: str | None = None
    tdm_reservation_header: str | None = None
    x_robots_tag: str | None = None
    route: str | None = None
    evidence_url: str | None = None
    notes: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> PolicyRow:
        raw = dict(raw)
        for k in ("reasons", "disallow", "allow", "ai_crawler_blocks", "notes"):
            raw[k] = tuple(raw.get(k) or ())
        if raw.get("ua_group") is not None:
            raw["ua_group"] = tuple(raw["ua_group"])
        return cls(**raw)


@dataclass(frozen=True)
class Refusal:
    host: str
    tier: str
    verdict: str
    reason: str


def urllib_fetcher(cfg: HarvestConfig) -> Fetcher:
    """Real fetcher (anonymous, generic UA). Not used by tests; HTTP errors become results."""

    def fetch(url: str) -> FetchResult:
        req = urllib.request.Request(url, headers={"User-Agent": DOWNLOAD_USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=cfg.fetch_timeout_s) as resp:
                body = resp.read(cfg.max_policy_bytes)
                return FetchResult(
                    resp.status, {k.lower(): v for k, v in resp.headers.items()}, body
                )
        except urllib.error.HTTPError as exc:
            return FetchResult(exc.code, {k.lower(): v for k, v in (exc.headers or {}).items()})

    return fetch


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


_SIGNAL_HEADERS = frozenset({"tdm-reservation", "x-robots-tag"})
_META_TAG = re.compile(r"<meta\b[^>]*>", re.IGNORECASE)
_ATTR = re.compile(r"""([a-zA-Z-]+)\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s>]+))""")


def html_tdm_reserved(body: bytes | str) -> bool:
    """True when the HTML carries ``<meta name="tdm-reservation" content="1">`` (TDMRep)."""
    text = body if isinstance(body, str) else body.decode("utf-8", errors="replace")
    for tag in _META_TAG.findall(text[:200_000]):
        attrs = {m[0].lower(): (m[1] or m[2] or m[3]).strip().lower() for m in _ATTR.findall(tag)}
        if attrs.get("name") == "tdm-reservation" and attrs.get("content") == "1":
            return True
    return False


def _try(fetch: Fetcher, url: str) -> tuple[FetchResult | None, str | None]:
    try:
        return fetch(url), None
    except Exception as exc:
        return None, f"{url}: {type(exc).__name__}: {exc}"


def evaluate_host(
    host: str,
    fetch: Fetcher,
    cfg: HarvestConfig | None = None,
    *,
    now: str | None = None,
    api: ApiRoute | None = None,
) -> PolicyRow:
    cfg = cfg or load_config()
    reserved: list[str] = []
    unknown: list[str] = []
    notes: list[str] = []  # D11: robots findings set aside because the API route covers the host
    via_api = api is not None and api.covers(host)
    row = PolicyRow(host=host, fetched_at=now or _now(), verdict=UNKNOWN)
    hdrs: dict[str, str] = {}

    res, err = _try(fetch, f"https://{host}/robots.txt")
    if res is None:
        (notes if via_api else unknown).append(f"robots.txt fetch failed: {err}")
    elif res.status == 200:
        hdrs.update(res.headers)
        text = res.body.decode("utf-8", errors="replace")
        robots = rb.parse_robots(text)
        group = rb.match_group(robots, cfg.ua_token)
        blocks = rb.ai_crawler_blocks(robots, cfg.ai_crawlers)
        row = replace(
            row,
            robots_status=200,
            robots_sha256=hashlib.sha256(res.body).hexdigest(),
            ua_group=group.agents if group else None,
            disallow=group.disallow if group else (),
            allow=group.allow if group else (),
            crawl_delay=group.crawl_delay if group else None,
            content_signal=dict(robots.content_signal),
            ai_crawler_blocks=tuple(blocks),
        )
        if robots.content_signal.get("ai-train") == "no":
            reserved.append("Content-Signal ai-train=no")
        if blocks:
            reserved.append(f"robots Disallow / for AI crawlers {blocks}")
        if group is not None and not rb.path_allowed(group, "/"):
            msg = f"robots Disallow / for group {list(group.agents)}"
            (notes if via_api else reserved).append(msg)
    elif res.status in (404, 410):
        row = replace(row, robots_status=res.status)  # no robots.txt = no robots restriction
    else:
        row = replace(row, robots_status=res.status)
        (notes if via_api else unknown).append(f"robots.txt HTTP {res.status}")

    res, err = _try(fetch, f"https://{host}/.well-known/tdmrep.json")
    if res is None:
        (notes if via_api else unknown).append(f"tdmrep.json fetch failed: {err}")
    elif res.status == 200:
        hdrs.update(res.headers)
        try:
            tdm, policy = rb.parse_tdmrep(res.body.decode("utf-8", errors="replace"))
            row = replace(row, tdmrep_reserved=tdm, tdmrep_policy=policy)
            if tdm:
                reserved.append("TDMRep tdm-reservation=1")
        except ValueError as exc:  # JSONDecodeError is a ValueError
            unknown.append(f"tdmrep.json malformed: {exc}")
    elif res.status in (404, 410):
        row = replace(row, tdmrep_reserved=False)
    else:
        (notes if via_api else unknown).append(f"tdmrep.json HTTP {res.status}")

    # HTML <meta name="tdm-reservation"> on the landing page (absent/unreachable page is
    # not a restriction and not an unknown: robots + tdmrep already decided those).
    res, _err = _try(fetch, f"https://{host}/")
    if res is not None and res.status == 200 and html_tdm_reserved(res.body):
        reserved.append('HTML <meta name="tdm-reservation" content="1">')
    if res is not None and res.status == 200:
        hdrs.update({k: v for k, v in res.headers.items() if k in _SIGNAL_HEADERS})

    row = replace(
        row,
        tdm_reservation_header=hdrs.get("tdm-reservation"),
        x_robots_tag=hdrs.get("x-robots-tag"),
    )
    reserved += rb.headers_reserve(hdrs, cfg.x_robots_reserve_tokens)
    if reserved:
        verdict = RESERVED
    elif unknown:
        verdict = UNKNOWN
    else:
        verdict = ALLOWED_API if notes else ALLOWED
    if via_api:
        row = replace(
            row, route="documented-api", evidence_url=api.evidence_url, notes=tuple(notes)
        )
    return replace(row, verdict=verdict, reasons=tuple(reserved + unknown))


def observe_headers(row: PolicyRow, headers: dict[str, str], cfg: HarvestConfig) -> PolicyRow:
    """Fold the response headers of the first item fetch into a row (never loosens a verdict)."""
    low = {k.lower(): v for k, v in headers.items()}
    extra = rb.headers_reserve(low, cfg.x_robots_reserve_tokens)
    if not extra:
        return row
    return replace(
        row,
        verdict=RESERVED,
        reasons=row.reasons + tuple(x for x in extra if x not in row.reasons),
        tdm_reservation_header=low.get("tdm-reservation", row.tdm_reservation_header),
        x_robots_tag=low.get("x-robots-tag", row.x_robots_tag),
    )


def decide(row: PolicyRow, tier: str, cfg: HarvestConfig) -> Refusal | None:
    """Refusal for items of ``tier`` on ``row``'s host, or None when allowed.

    T4 (no licence, relies on the TDM exception): anything but ``allowed`` refuses.
    Licensed tiers: a ``reserved`` host refuses while D8 is on (default), even for CC items.
    """
    reason = "; ".join(row.reasons) or row.verdict
    if tier == TDM_ONLY and row.verdict != ALLOWED:
        return Refusal(row.host, tier, row.verdict, f"T4 on {row.verdict} host: {reason}")
    if row.verdict == RESERVED and cfg.d8_block_licensed_on_reserved:
        return Refusal(row.host, tier, row.verdict, f"D8: reserved host blocks all tiers: {reason}")
    return None


def refusals_for(
    hosts: Iterable[str], rows: dict[str, PolicyRow], tier: str, cfg: HarvestConfig
) -> list[Refusal]:
    """Refusals for ``hosts``; raises :class:`PolicyMissing` when any host has no row."""
    missing = sorted({h for h in hosts if h not in rows})
    if missing:
        raise PolicyMissing(
            f"no harvest policy row for host(s) {missing}: run `marinedata harvest policy`"
        )
    out = (decide(rows[h], tier, cfg) for h in sorted(set(hosts)))
    return [r for r in out if r is not None]


def save_rows(path: Path, rows: Iterable[PolicyRow]) -> None:
    merged = load_rows(path) if path.exists() else {}
    merged.update({r.host: r for r in rows})
    doc = {"version": 1, "rows": [merged[h].to_dict() for h in sorted(merged)]}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n")


def load_rows(path: Path) -> dict[str, PolicyRow]:
    doc = json.loads(path.read_text())
    return {r["host"]: PolicyRow.from_dict(r) for r in doc.get("rows", [])}

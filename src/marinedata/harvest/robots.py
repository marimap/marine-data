"""Pure parsers: robots.txt groups, Content-Signal, TDMRep JSON, reservation headers."""

from __future__ import annotations

import contextlib
import json
import re
from dataclasses import dataclass, field


@dataclass(frozen=True)
class RobotsGroup:
    agents: tuple[str, ...]
    disallow: tuple[str, ...] = ()
    allow: tuple[str, ...] = ()
    crawl_delay: float | None = None


@dataclass(frozen=True)
class Robots:
    groups: tuple[RobotsGroup, ...] = ()
    content_signal: dict[str, str] = field(default_factory=dict)


def parse_content_signal(value: str) -> dict[str, str]:
    """``search=yes, ai-train=no, use=reference`` -> ``{"search": "yes", ...}`` (lower-cased)."""
    out: dict[str, str] = {}
    for part in value.split(","):
        key, sep, val = part.partition("=")
        if sep and key.strip():
            out[key.strip().lower()] = val.strip().lower()
    return out


def parse_robots(text: str) -> Robots:
    groups: list[RobotsGroup] = []
    signal: dict[str, str] = {}
    agents: list[str] = []
    dis: list[str] = []
    alw: list[str] = []
    delay: float | None = None
    in_rules = False

    def flush() -> None:
        if agents:
            groups.append(RobotsGroup(tuple(agents), tuple(dis), tuple(alw), delay))

    for raw in text.splitlines():
        line = raw.split("#", 1)[0].strip()
        key, sep, val = line.partition(":")
        if not sep:
            continue
        key, val = key.strip().lower(), val.strip()
        if key == "user-agent":
            if in_rules:
                flush()
                agents, dis, alw, delay, in_rules = [], [], [], None, False
            agents.append(val.lower())
        elif key == "content-signal":
            signal.update(parse_content_signal(val))
        elif key in ("disallow", "allow", "crawl-delay") and agents:
            in_rules = True
            if key == "disallow" and val:
                dis.append(val)
            elif key == "allow" and val:
                alw.append(val)
            elif key == "crawl-delay":
                with contextlib.suppress(ValueError):
                    delay = float(val)
    flush()
    return Robots(tuple(groups), signal)


def match_group(robots: Robots, ua_token: str) -> RobotsGroup | None:
    """RFC 9309: the group naming our token wins; otherwise ``*``; otherwise none."""
    token = ua_token.lower()
    for g in robots.groups:
        if any(a != "*" and a in token for a in g.agents):
            return g
    for g in robots.groups:
        if "*" in g.agents:
            return g
    return None


def ai_crawler_blocks(robots: Robots, ai_crawlers: tuple[str, ...]) -> list[str]:
    """Named AI crawlers that a group blanket-disallows (``Disallow: /``)."""
    named = {c.lower() for c in ai_crawlers}
    hit = {a for g in robots.groups if "/" in g.disallow for a in g.agents if a in named}
    return sorted(hit)


def _pattern(rule: str) -> re.Pattern[str]:
    body = re.escape(rule).replace(r"\*", ".*")
    return re.compile(body[:-2] + "$" if body.endswith(r"\$") else body)


def path_allowed(group: RobotsGroup | None, path: str) -> bool:
    """Longest matching rule wins; Allow wins a tie (RFC 9309 §2.2.2)."""
    if group is None:
        return True
    best_len, allowed = -1, True
    for rules, verdict in ((group.disallow, False), (group.allow, True)):
        for rule in rules:
            if _pattern(rule).match(path) and (
                len(rule) > best_len or (len(rule) == best_len and verdict)
            ):
                best_len, allowed = len(rule), verdict
    return allowed


def parse_tdmrep(text: str) -> tuple[bool, str | None]:
    """``(reserved, policy_url)``; raises ValueError on malformed JSON (caller -> unknown)."""
    data = json.loads(text)
    entries = data if isinstance(data, list) else [data]
    reserved, policy = False, None
    for e in entries:
        if not isinstance(e, dict):
            raise ValueError("tdmrep.json entries must be objects")
        if str(e.get("tdm-reservation", "0")).strip() == "1":
            reserved = True
            policy = policy or e.get("tdm-policy")
    return reserved, policy


def headers_reserve(headers: dict[str, str], tokens: tuple[str, ...]) -> list[str]:
    """Reasons a response's headers reserve TDM/AI use (header names lower-cased)."""
    reasons: list[str] = []
    if str(headers.get("tdm-reservation", "")).strip() == "1":
        reasons.append("tdm-reservation header = 1")
    xrt = headers.get("x-robots-tag", "").lower()
    hit = sorted(t for t in tokens if re.search(rf"\b{re.escape(t)}\b", xrt))
    if hit:
        reasons.append(f"X-Robots-Tag: {','.join(hit)}")
    return reasons

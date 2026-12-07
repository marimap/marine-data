"""Extend-mode refresh of the Hub's root ``croissant.json`` (the pool config is already in it).

Compared with :func:`marinedata.pool_card_fixup.merge_croissant` (insert once), here the pool's
shard ``FileObject``s that the root already lists must be identical (an old shard that changed is
an error); new ones are appended, the ``pretrain-pool`` record set is replaced by the pool's
current one, the ``repo`` digest is recomputed and ``version`` / ``datePublished`` / ``citeAs`` /
description are bumped. Nothing else changes."""

from __future__ import annotations

import copy
import re

from .pool_card_fixup import _repo_digest, croissant_is_additive
from .pool_card_merge import CONFIG_ID, CardMergeError
from .pool_card_totals import _DESC


def extend_croissant(root: dict, pool: dict, tag: str, date: str, new_sources: int) -> dict:
    """``root`` with the pool record's distribution extended; raises on any non-extending change."""
    new_rec = [r for r in pool["recordSet"] if r.get("@id") == CONFIG_ID]
    if len(new_rec) != 1:
        raise CardMergeError(f"pool croissant.json must have exactly one {CONFIG_ID} record set")
    if _repo_digest(root["distribution"]) != root["distribution"][0].get("sha256"):
        raise CardMergeError("root croissant.json repo digest does not match its shards")
    by_id = {d.get("@id"): d for d in root["distribution"]}
    if not any(i and str(i).startswith(f"{CONFIG_ID}/") for i in by_id):
        raise CardMergeError(f"root croissant.json has no {CONFIG_ID} shards: not an extension")
    out = copy.deepcopy(root)
    for d in pool["distribution"]:
        if d.get("@id") == "repo":
            continue
        old = by_id.get(d.get("@id"))
        if old is None:
            out["distribution"].append(copy.deepcopy(d))
        elif old != d:
            raise CardMergeError(f"distribution entry {d.get('@id')!r} differs from the Hub's")
    repo = next(d for d in out["distribution"] if d.get("@id") == "repo")
    repo["sha256"] = _repo_digest(out["distribution"])
    swapped, seen = [], False
    for r in out["recordSet"]:
        seen = seen or r.get("@id") == CONFIG_ID
        swapped.append(copy.deepcopy(new_rec[0]) if r.get("@id") == CONFIG_ID else r)
    if not seen:
        raise CardMergeError(f"root croissant.json has no {CONFIG_ID} record set to refresh")
    out["recordSet"] = swapped
    out["license"] = [
        *out["license"],
        *(u for u in pool.get("license", []) if u not in out["license"]),
    ]
    m = _DESC.search(out.get("description", ""))
    if not m:
        raise CardMergeError("croissant description: 'vX: N configurations built from M source(s)'")
    out["description"] = _DESC.sub(
        f"{tag}: {m[2]} configurations built from {int(m[3]) + new_sources} source(s)",
        out["description"],
        count=1,
    )
    cite, n = re.subn(
        r"version = \{[\d.]+\}", f"version = {{{tag.lstrip('v')}}}", out.get("citeAs", "")
    )
    if n != 1:
        raise CardMergeError("croissant citeAs: expected one version = {...}")
    out["citeAs"], out["version"], out["datePublished"] = cite, tag.lstrip("v"), date
    return out


def extend_problems(old: dict, new: dict) -> list[str]:
    """Problems if ``new`` is more than ``old`` plus the refreshed pool record (empty when fine)."""
    stripped = copy.deepcopy(old)
    stripped["recordSet"] = [r for r in old["recordSet"] if r.get("@id") != CONFIG_ID]
    return croissant_is_additive(stripped, new)

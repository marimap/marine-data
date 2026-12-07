"""Version, config count and root ``croissant.json`` for an additive pool release.

``pool_card_merge`` inserts the new config into the Hub README; this module updates the places the
card states the current version and the config count, and merges the pool's Croissant record into
the root record. Both refuse (never guess) when an anchor is missing or appears more than once, and
both only add: every existing Croissant record and every existing README line, except the three
version/count statements, stays as it was."""

from __future__ import annotations

import copy
import hashlib
import json
import re

from .pool_card_merge import CONFIG_ID, CardMergeError, front_matter

# top-level keys an additive release restates (version, date, counts in the text)
VERSION_KEYS = ("version", "datePublished", "description", "citeAs")
_CONFIG_LINE = re.compile(r"^- config_name: ", re.MULTILINE)
_SENTENCE = re.compile(r"The data ships as \d+ streamable Parquet configurations\.")
_RELEASE = re.compile(r"The current release is v[\d.]+ \(published [\d-]+\)")
_COUNT_ROW = re.compile(r"^\| Configurations \| \d+ \(", re.MULTILINE)
_VERSION_ROW = re.compile(
    r"^\| Current version \| v[\d.]+(?:, built [\d-]+)?, published [\d-]+ \|$", re.M
)


def config_count(readme: str) -> int:
    """Number of entries in the front matter's ``configs:`` list (not ``dataset_info:``)."""
    fm, _ = front_matter(readme)
    if fm.count("configs:") != 1 or fm.count("dataset_info:") != 1:
        raise CardMergeError("front matter: need exactly one configs: and one dataset_info:")
    start, stop = fm.index("configs:"), fm.index("dataset_info:")
    if stop < start:
        raise CardMergeError("front matter: dataset_info: comes before configs:")
    return len(_CONFIG_LINE.findall("\n".join(fm[start:stop])))


def _sub_once(pattern: re.Pattern[str], repl: str, text: str, what: str) -> str:
    found = pattern.findall(text)
    if len(found) != 1:
        raise CardMergeError(f"{what}: expected exactly one match, found {len(found)}")
    return pattern.sub(lambda _m: repl, text, count=1)


def update_card_version(readme: str, tag: str, date: str) -> str:
    """The merged README with the version and config-count statements brought up to date."""
    n = config_count(readme)
    out = _sub_once(
        _SENTENCE,
        f"The data ships as {n} streamable Parquet configurations.",
        readme,
        "intro sentence",
    )
    out = _sub_once(
        _RELEASE, f"The current release is {tag} (published {date})", out, "current release"
    )
    out = _sub_once(_COUNT_ROW, f"| Configurations | {n} (", out, "Configurations row")
    return _sub_once(
        _VERSION_ROW, f"| Current version | {tag}, published {date} |", out, "Current version row"
    )


def _repo_digest(distribution: list[dict]) -> str:
    shards = [
        d for d in distribution if d.get("@type") == "cr:FileObject" and d.get("@id") != "repo"
    ]
    return hashlib.sha256(
        "\n".join(sorted(f"{s['sha256']}  {s['@id']}" for s in shards)).encode()
    ).hexdigest()


def merge_croissant(root: dict, pool: dict) -> dict:
    """``root`` plus the pool config: its shards, file set, record set and missing licences.

    The ``repo`` digest is recomputed with the builder's rule over all shards (the rule is checked
    to reproduce the current digest first). Nothing existing is removed or edited.
    """
    ids = {d.get("@id") for d in root["distribution"]}
    rec_ids = {r.get("@id") for r in root["recordSet"]}
    new_dist = [d for d in pool["distribution"] if d.get("@id") != "repo"]
    new_rec = [r for r in pool["recordSet"] if r.get("@id") == CONFIG_ID]
    if CONFIG_ID in rec_ids or any(d.get("@id") in ids for d in new_dist):
        raise CardMergeError(f"root croissant.json already has the {CONFIG_ID} record")
    if len(new_rec) != 1:
        raise CardMergeError(f"pool croissant.json must have exactly one {CONFIG_ID} record set")
    if _repo_digest(root["distribution"]) != root["distribution"][0].get("sha256"):
        raise CardMergeError("root croissant.json repo digest does not match its shards")
    out = copy.deepcopy(root)
    out["distribution"] = [*out["distribution"], *copy.deepcopy(new_dist)]
    out["recordSet"] = [*out["recordSet"], *copy.deepcopy(new_rec)]
    repo = next(d for d in out["distribution"] if d.get("@id") == "repo")
    repo["sha256"] = _repo_digest(out["distribution"])
    out["license"] = [
        *out["license"],
        *(u for u in pool.get("license", []) if u not in out["license"]),
    ]
    return out


def croissant_is_additive(old: dict, new: dict) -> list[str]:
    """Problems if ``new`` is not ``old`` plus additions (empty list when it is)."""
    bad = []
    for key in old:
        if key in ("distribution", "recordSet", "license") or key in VERSION_KEYS:
            continue
        if new.get(key) != old[key]:
            bad.append(f"top-level {key} changed")
    for key in ("distribution", "recordSet", "license"):
        changed = [x for x in old[key] if x not in new[key]]
        for x in changed:
            if not (key == "distribution" and x.get("@id") == "repo"):
                bad.append(f"{key}: existing entry {x.get('@id', x)!r} changed or removed")
    return bad


def dump(doc: dict) -> str:
    return json.dumps(doc, indent=2, ensure_ascii=False) + "\n"

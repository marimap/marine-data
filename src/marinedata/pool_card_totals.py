"""Totals, config table, versions block and Croissant version for an additive pool release.

``pool_card_merge`` inserts the new config's blocks and ``pool_card_fixup`` updates the version and
config-count statements. This module brings the other statements a new config makes wrong: the
source count and licence list, the summary and Licensing tables, the Supported-tasks row, the
versions block and the root Croissant ``version`` / ``datePublished`` / description. Every anchor
must match exactly once (or the config must be new); otherwise it raises
:class:`CardMergeError`."""

from __future__ import annotations

import copy
import re

from .pool_card_merge import CONFIG_ID, VERSIONS_HEADING, CardMergeError

_ATTR_ROW = re.compile(r"^\| ([\w.-]+) \| .* \| \[([^\]]+)\]\((https?://[^)]+)\) \| \d+ \|$")
_REGION_ROW = re.compile(r"^\| ([^|]+) \| (\d+) \|$")
_SOURCES_ROW = re.compile(
    r"^\| Sources \| (\d+), all permitting commercial use \(([^)]*)\) \|$", re.M
)
_IMAGES_ROW = re.compile(r"^\| Images \| .*\|$", re.M)
_POOL_ROW = re.compile(r"^\| Unlabelled pool \| .*\|$", re.M)
_INTRO_ADD = re.compile(
    r" The `pretrain-pool` config adds [\d,]+ unlabelled images from \d+ further sources\."
)
_VERSION_BLOCK = re.compile(r"^\*\*v[\d.]+\*\*$", re.M)
_DESC = re.compile(r"(v[\d.]+): (\d+) configurations built from (\d+) source\(s\)")


def pool_sources(section: str) -> dict[str, tuple[str, str]]:
    """``{source id: (licence id, licence url)}`` from the section's Attribution table."""
    out: dict[str, tuple[str, str]] = {}
    for line in section.split("\n"):
        m = _ATTR_ROW.match(line)
        if m and m[1] not in out:
            out[m[1]] = (m[2], m[3])
    if not out:
        raise CardMergeError("pool card section: no Attribution rows found")
    return out


def pool_regions(section: str) -> tuple[list[str], list[str]]:
    """``(regions with images, empty regions)`` from the Region table and the 'here:' note."""
    lines = section.split("\n")
    start = next((i for i, ln in enumerate(lines) if ln == "| Region | Images |"), None)
    regions: list[str] = []
    if start is not None:
        for ln in lines[start + 2 :]:
            m = _REGION_ROW.match(ln)
            if not m:
                break
            regions.append(m[1].strip())
    note = re.search(r"is empty in this release \(here: ([^)]*)\)", section)
    return regions, [r.strip() for r in note[1].split(",")] if note else []


def licence_label(spdx: str) -> str:
    """The card's spelling of a licence id: CC-BY-4.0 -> CC BY 4.0, CC0-1.0 -> CC0 1.0."""
    if spdx.startswith("CC-BY-"):
        return "CC BY " + spdx[len("CC-BY-") :]
    return "CC0 1.0" if spdx == "CC0-1.0" else spdx


def _once(pattern: re.Pattern[str], text: str, what: str) -> re.Match[str]:
    found = list(pattern.finditer(text))
    if len(found) != 1:
        raise CardMergeError(f"{what}: expected exactly one match, found {len(found)}")
    return found[0]


def _licensing_table_end(lines: list[str]) -> tuple[int, set[str]]:
    heads = [i for i, ln in enumerate(lines) if ln == "## Licensing"]
    if len(heads) != 1:
        raise CardMergeError(f"## Licensing: expected one heading, found {len(heads)}")
    head = next((i for i in range(heads[0], len(lines)) if lines[i].startswith("| Source |")), None)
    if head is None:
        raise CardMergeError("Licensing matrix (| Source | ... |) not found")
    last = head
    while last + 1 < len(lines) and lines[last + 1].startswith("|"):
        last += 1
    ids = {m[1] for ln in lines[head + 2 : last + 1] if (m := re.match(r"^\| `([^`]+)` \|", ln))}
    return last, ids


def new_source_count(hub_readme: str, section: str) -> int:
    """How many of the section's sources the Hub's Licensing matrix does not list yet."""
    _, have = _licensing_table_end(hub_readme.split("\n"))
    return len([s for s in pool_sources(section) if s not in have])


def add_licensing_rows(readme: str, sources: dict[str, tuple[str, str]]) -> tuple[str, int]:
    """Licensing-matrix rows for sources it lacks; ``(readme, number added)``."""
    lines = readme.split("\n")
    last, have = _licensing_table_end(lines)
    rows = [
        f"| `{sid}` | [{licence_label(lic)}]({url}) | none (unlabelled) | "
        f"{sid} ({licence_label(lic)}); creator and record per image in "
        '"Attribution (pretrain-pool)" | open |'
        for sid, (lic, url) in sorted(sources.items())
        if sid not in have
    ]
    return "\n".join([*lines[: last + 1], *rows, *lines[last + 1 :]]), len(rows)


def update_summary(readme: str, sources: dict[str, tuple[str, str]], added: int, rows: int) -> str:
    """Sources row (count and licence list), the Unlabelled pool row and the intro sentence."""
    m = _once(_SOURCES_ROW, readme, "Sources row")
    labels = [x.strip() for x in m[2].split(",")]
    labels += [x for x in map(licence_label, (v[0] for v in sources.values())) if x not in labels]
    out = (
        readme[: m.start()]
        + (
            f"| Sources | {int(m[1]) + added}, all permitting commercial use "
            f"({', '.join(labels)}) |"
        )
        + readme[m.end() :]
    )
    n = len(sources)
    pool = (
        f"| Unlabelled pool | {rows:,} images (`{CONFIG_ID}`, {n} sources, T0/T1 licences only) |"
    )
    if _POOL_ROW.search(out):
        out = _POOL_ROW.sub(lambda _m: pool, out, count=1)
    else:
        i = _once(_IMAGES_ROW, out, "Images row")
        out = out[: i.end()] + "\n" + pool + out[i.end() :]
    add = f" The `{CONFIG_ID}` config adds {rows:,} unlabelled images from {n} further sources."
    if _INTRO_ADD.search(out):
        return _INTRO_ADD.sub(lambda _m: add, out, count=1)
    marker = "and the licence and attribution of its source."
    if out.count(marker) != 1:
        raise CardMergeError(f"intro paragraph: expected exactly one {marker!r}")
    return out.replace(marker, marker + add, 1)


def add_config_row(readme: str, rows: int, ids: list[str]) -> str:
    """The pool's row in the Supported-tasks table, before the first frozen-config row."""
    if f"| `{CONFIG_ID}` | " in readme:
        raise CardMergeError(f"the Supported-tasks table already has a {CONFIG_ID} row")
    lines = readme.split("\n")
    at = [i for i, ln in enumerate(lines) if ln.startswith("| `") and "Frozen prior-release" in ln]
    if not at:
        raise CardMergeError("Supported-tasks table: no frozen-config row to insert before")
    src = ", ".join(f"`{s}`" for s in sorted(ids))
    row = (
        f"| `{CONFIG_ID}` | Unlabelled pretraining | {rows:,} (train {rows:,}) | {src} | "
        "One row per "
        "image; no labels. T0/T1 licences only; see Curation and QC (pretrain-pool). |"
    )
    return "\n".join([*lines[: at[0]], row, *lines[at[0] :]])


def add_versions_block(
    readme: str,
    tag: str,
    date: str,
    rows: int,
    ids: list[str],
    regions: list[str],
    empty: list[str],
    gates: list[str],
) -> str:
    """A short ``**vX**`` block above the newest existing one, same shape as the earlier blocks."""
    lines = readme.split("\n")
    if f"**{tag}**" in lines:
        raise CardMergeError(f"the versions section already has a {tag} block")
    h = lines.index(VERSIONS_HEADING)
    first = next((i for i in range(h, len(lines)) if _VERSION_BLOCK.match(lines[i])), None)
    if first is None:
        raise CardMergeError("versions section: no existing **vX** block to insert before")
    reg = f"{len(regions)} regions ({', '.join(regions)})" if regions else "no region labels"
    gone = f" {', '.join(empty)} is empty in this release." if empty else ""
    block = [
        f"**{tag}**",
        "",
        f"- **Added:** the `{CONFIG_ID}` config: {rows:,} unlabelled images from {len(ids)} "
        "sources "
        f"({', '.join(f'`{s}`' for s in sorted(ids))}), {reg}, `train` only, T0/T1 licences "
        f"only.{gone}",
        f"- **Gates:** {len(gates)} required gates passed ({', '.join(gates)}).",
        "- **Unchanged:** the data of every earlier config. Files are only added; the card, its "
        "totals and the root `croissant.json` are updated.",
        "",
    ]
    return "\n".join([*lines[:first], *block, *lines[first:]])


def update_citation_version(readme: str, tag: str) -> str:
    """The BibTeX ``version`` of the Citation block."""
    pat = re.compile(r"^  version = \{[\d.]+\},$", re.M)
    _once(pat, readme, "BibTeX version")
    return pat.sub(f"  version = {{{tag.lstrip('v')}}},", readme, count=1)


def update_card_totals(
    readme: str, section: str, tag: str, date: str, rows: int, gates: list[str]
) -> str:
    """All of the above for the merged README of an additive pool release."""
    sources = pool_sources(section)
    regions, empty = pool_regions(section)
    out, added = add_licensing_rows(readme, sources)
    out = update_summary(out, sources, added, rows)
    out = add_config_row(out, rows, list(sources))
    out = add_versions_block(out, tag, date, rows, list(sources), regions, empty, gates)
    return update_citation_version(out, tag)


def bump_croissant(doc: dict, tag: str, date: str, new_sources: int) -> dict:
    """Root croissant with ``version``, ``datePublished``, ``citeAs`` and the description counts."""
    out = copy.deepcopy(doc)
    version = tag.lstrip("v")
    m = _DESC.search(out.get("description", ""))
    if not m:
        raise CardMergeError("croissant description: 'vX: N configurations built from M source(s)'")
    out["description"] = _DESC.sub(
        f"{tag}: {int(m[2]) + 1} configurations built from {int(m[3]) + new_sources} source(s)",
        out["description"],
        count=1,
    )
    cite, n = re.subn(r"version = \{[\d.]+\}", f"version = {{{version}}}", out.get("citeAs", ""))
    if n != 1:
        raise CardMergeError("croissant citeAs: expected one version = {...}")
    out["citeAs"], out["version"], out["datePublished"] = cite, version, date
    return out

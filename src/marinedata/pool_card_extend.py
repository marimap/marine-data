"""Extend-mode refresh of the Hub README for a pool that is already on the Hub (v1.3.0 -> v1.4.0).

:mod:`marinedata.pool_card_merge` and :mod:`marinedata.pool_card_totals` insert the pool once and
refuse when it is there. This module updates in place, with the same functions where they already
accept an existing pool (summary, licensing rows, version statements, BibTeX) and replacements
where they do not: the ``pretrain-pool`` entries of the front matter (``configs:`` and
``dataset_info:``), the card section, the Supported-tasks row, a new versions block and table row,
the "Please also cite" list and the ``sources`` config file. Every anchor must match exactly once;
otherwise :class:`CardMergeError`. Text outside these blocks is byte-identical."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence

from .pool_card_fixup import update_card_version
from .pool_card_merge import CONFIG_ID, VERSIONS_HEADING, CardMergeError, front_matter, pool_blocks
from .pool_card_totals import (
    _POOL_ROW,
    _VERSION_BLOCK,
    add_licensing_rows,
    pool_regions,
    pool_sources,
    update_citation_version,
    update_summary,
)

SECTION_HEAD = "## Attribution (pretrain-pool)"
CITE_HEAD = "Please also cite the sources you use:"
_OWN_HEADINGS = {SECTION_HEAD, "## Curation and QC (pretrain-pool)"}
_ENTRY = re.compile(r"^- config_name: (\S+)$")


def _entry(lines: list[str], lo: int, hi: int, name: str) -> tuple[int, int]:
    """``[start, stop)`` of the ``- config_name: name`` entry inside ``lines[lo:hi]``."""
    starts = [i for i in range(lo, hi) if _ENTRY.match(lines[i])]
    hits = [i for i in starts if _ENTRY.match(lines[i]).group(1) == name]  # type: ignore[union-attr]
    if len(hits) != 1:
        raise CardMergeError(f"front matter: expected one entry for {name}, found {len(hits)}")
    nxt = [i for i in starts if i > hits[0]]
    return hits[0], (nxt[0] if nxt else hi)


def replace_front_matter(hub: str, pool_readme: str) -> str:
    """The pool's ``configs:`` and ``dataset_info:`` entries replaced by the pool README's."""
    configs, info = pool_blocks(pool_readme)
    # The local README also declares the `sources` config (the build gates need it); the Hub
    # already has that entry, so only the pool's own entries are taken over.
    configs, info = (b[slice(*_entry(b, 0, len(b), CONFIG_ID))] for b in (configs, info))
    fm, end = front_matter(hub)
    lines = hub.split("\n")
    d = 1 + fm.index("dataset_info:")
    c = 1 + fm.index("configs:")
    ci, ce = _entry(lines, d + 1, end, CONFIG_ID)  # dataset_info first: later indexes stay valid
    lines[ci:ce] = info
    cc, cx = _entry(lines, c + 1, d, CONFIG_ID)
    lines[cc:cx] = configs
    return "\n".join(lines)


def replace_section(hub: str, section: str) -> str:
    """The card section (Attribution + Curation and QC) replaced; it must be the only text
    between its first heading and the versions heading."""
    lines = hub.split("\n")
    heads = [i for i, ln in enumerate(lines) if ln == SECTION_HEAD]
    h = [i for i, ln in enumerate(lines) if ln == VERSIONS_HEADING]
    if len(heads) != 1 or len(h) != 1 or heads[0] > h[0]:
        raise CardMergeError("card: the pool section or the versions heading is not found once")
    other = [
        ln for ln in lines[heads[0] : h[0]] if ln.startswith("## ") and ln not in _OWN_HEADINGS
    ]
    if other:
        raise CardMergeError(f"card: unexpected section {other[0]!r} inside the pool block")
    return "\n".join([*lines[: heads[0]], *section.rstrip("\n").split("\n"), "", *lines[h[0] :]])


def add_acknowledgements(section: str, texts: Mapping[str, str]) -> str:
    """A ``### Acknowledgements (pretrain-pool)`` block (one line per source, from the registry
    citation) before the QC section, or at the end when there is none."""
    if not texts:
        return section
    block = "### Acknowledgements (pretrain-pool)\n\n" + "".join(
        f"- `{sid}`: {text}\n" for sid, text in sorted(texts.items())
    )
    marker = "## Curation and QC (pretrain-pool)"
    if marker in section:
        head, tail = section.split(marker, 1)
        return head.rstrip("\n") + "\n\n" + block + "\n" + marker + tail
    return section.rstrip("\n") + "\n\n" + block


def previous_pool_rows(readme: str) -> int:
    m = re.search(r"^\| Unlabelled pool \| ([\d,]+) images", readme, re.M)
    if not m:
        raise CardMergeError("summary table: no 'Unlabelled pool' row with a count")
    return int(m[1].replace(",", ""))


def replace_config_row(readme: str, rows: int, ids: Sequence[str]) -> str:
    """The pool's row of the Supported-tasks table, rewritten with the new counts and sources."""
    pat = re.compile(r"^\| `" + CONFIG_ID + r"` \| .*\|$", re.M)
    found = pat.findall(readme)
    if len(found) != 1:
        raise CardMergeError(f"Supported-tasks table: expected one {CONFIG_ID} row, {len(found)}")
    src = ", ".join(f"`{s}`" for s in sorted(ids))
    row = (
        f"| `{CONFIG_ID}` | Unlabelled pretraining | {rows:,} (train {rows:,}) | {src} | "
        "One row per image; no labels. T0/T1 licences only; see Curation and QC (pretrain-pool). |"
    )
    return pat.sub(lambda _m: row, readme, count=1)


def add_extend_versions(
    readme: str, tag: str, date: str, rows: int, added: int, ids: Sequence[str],
    regions: Sequence[str], empty: Sequence[str], gates: Sequence[str],
) -> str:  # fmt: skip
    """The ``**vX**`` block (above the newest) and the versions-table row of an extension."""
    lines = readme.split("\n")
    if f"**{tag}**" in lines:
        raise CardMergeError(f"the versions section already has a {tag} block")
    h = lines.index(VERSIONS_HEADING)
    first = next((i for i in range(h, len(lines)) if _VERSION_BLOCK.match(lines[i])), None)
    header = next((i for i in range(h, len(lines)) if lines[i].startswith("| Version |")), None)
    if first is None or header is None:
        raise CardMergeError("versions section: no **vX** block or no versions table")
    last = header
    while last + 1 < len(lines) and lines[last + 1].startswith("|"):
        last += 1
    reg = f"{len(regions)} regions ({', '.join(regions)})" if regions else "no region labels"
    gone = f" {', '.join(empty)} is empty in this release." if empty else ""
    block = [
        f"**{tag}**",
        "",
        f"- **Added:** {added:,} images to the `{CONFIG_ID}` config ({rows:,} in total from "
        f"{len(ids)} sources: {', '.join(f'`{s}`' for s in sorted(ids))}), {reg}, `train` only, "
        f"T0/T1 licences only, in new shards.{gone}",
        f"- **Gates:** {len(gates)} required gates passed ({', '.join(gates)}).",
        "- **Unchanged:** every earlier file, including the `pretrain-pool` shards of the "
        "previous release (byte-identical). The card, its totals and the root `croissant.json` "
        "are updated.",
        "",
    ]
    row = (
        f"| {tag} | {date} | Additive: `{CONFIG_ID}` grows by {added:,} images to {rows:,} from "
        f"{len(ids)} sources, in new shards; the `sources` config gains the pool sources. Every "
        "earlier file is unchanged. |"
    )
    out = [*lines[:first], *block, *lines[first : last + 1], row, *lines[last + 1 :]]
    return "\n".join(out)


def add_cite_entries(readme: str, citations: Mapping[str, str]) -> str:
    """``- `sid`: citation`` lines for pool sources the list lacks, after its last bullet."""
    lines = readme.split("\n")
    heads = [i for i, ln in enumerate(lines) if ln == CITE_HEAD]
    if len(heads) != 1:
        raise CardMergeError(f"card: expected one {CITE_HEAD!r} line, found {len(heads)}")
    last = heads[0] + 1
    while last + 1 < len(lines) and lines[last + 1].startswith("- `"):
        last += 1
    if last == heads[0] + 1 and not lines[last].startswith("- `"):
        last = heads[0]
    have = {m[1] for ln in lines[heads[0] : last + 1] if (m := re.match(r"^- `([^`]+)`:", ln))}
    new = [f"- `{s}`: {c}" for s, c in sorted(citations.items()) if s not in have]
    return "\n".join([*lines[: last + 1], *new, *lines[last + 1 :]])


def add_sources_file(readme: str, path: str, n_rows: int) -> str:
    """The ``sources`` config: a literal ``path:`` gets the new file added; a glob already
    matches it. ``dataset_info`` ``num_examples`` of that entry grows by ``n_rows``."""
    fm, end = front_matter(readme)
    lines = readme.split("\n")
    d = 1 + fm.index("dataset_info:")
    c = 1 + fm.index("configs:")
    cs, ce = _entry(lines, c + 1, d, "sources")
    for i in range(cs, ce):
        m = re.match(r"^(\s+path: )(\S+)$", lines[i])
        if m and "*" not in m[2] and not m[2].startswith("["):
            lines[i] = f"{m[1]}[{m[2]}, {path}]"
    ds, de = _entry(lines, d + 1, end, "sources")
    hit = [i for i in range(ds, de) if re.match(r"^\s+num_examples: \d+$", lines[i])]
    if len(hit) != 1:
        raise CardMergeError(f"dataset_info sources: expected one num_examples, found {len(hit)}")
    n = int(lines[hit[0]].split(": ")[1]) + n_rows
    lines[hit[0]] = re.sub(r"\d+$", str(n), lines[hit[0]])
    return "\n".join(lines)


def extend_card(
    hub: str, pool_readme: str, section: str, tag: str, date: str, rows: int,
    gates: Sequence[str], citations: Mapping[str, str], ack: Mapping[str, str],
    sources_file: str | None = None, sources_rows: int = 0,
) -> str:  # fmt: skip
    """The Hub README of a v1.4.0-style extension; see the module docstring."""
    section = add_acknowledgements(section, ack)
    sources, (regions, empty) = pool_sources(section), pool_regions(section)
    added = rows - previous_pool_rows(hub)
    out = replace_front_matter(hub, pool_readme)
    out = replace_section(out, section)
    out, n_new = add_licensing_rows(out, sources)
    out = update_summary(out, sources, n_new, rows)
    out = replace_config_row(out, rows, list(sources))
    out = add_extend_versions(out, tag, date, rows, added, list(sources), regions, empty, gates)
    out = update_card_version(out, tag, date)
    out = update_citation_version(out, tag)
    out = add_cite_entries(out, citations)
    if sources_file and sources_rows:
        out = add_sources_file(out, sources_file, sources_rows)
    if not _POOL_ROW.search(out):
        raise CardMergeError("summary table lost the Unlabelled pool row")
    return out

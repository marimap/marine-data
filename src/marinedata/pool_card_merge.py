"""Merge a pretrain-pool release into the CURRENT Hub README, additively.

Four insertions, nothing else changes (every other byte of the Hub README is kept):

* the pool ``configs:`` entry, directly before the top-level ``dataset_info:`` line;
* the pool ``dataset_info`` entry, at the end of the front matter (``dataset_info`` must be the
  last front-matter key);
* the pool card section (``CARD_SECTION.md``: Attribution and Curation and QC), directly before
  ``## Versions and changelog``;
* one row for the new version at the end of the versions table.

An anchor that is missing or ambiguous, or a README that already has the config, raises
:class:`CardMergeError`: a merge that cannot be exact is never guessed."""

from __future__ import annotations

import re

CONFIG_ID = "pretrain-pool"
VERSIONS_HEADING = "## Versions and changelog"
_TOP_KEY = re.compile(r"[A-Za-z_][\w-]*:")


class CardMergeError(ValueError):
    """The Hub README cannot take the pool blocks without touching anything else."""


def front_matter(text: str) -> tuple[list[str], int]:
    """The front-matter lines (without the fences) and the index of the closing ``---`` line."""
    lines = text.split("\n")
    if not lines or lines[0] != "---":
        raise CardMergeError("README has no YAML front matter")
    try:
        end = lines.index("---", 1)
    except ValueError as exc:
        raise CardMergeError("README front matter is not closed") from exc
    return lines[1:end], end


def pool_blocks(pool_readme: str) -> tuple[list[str], list[str]]:
    """``(configs entry lines, dataset_info entry lines)`` of the pool's own README."""
    fm, _ = front_matter(pool_readme)
    try:
        c, d = fm.index("configs:"), fm.index("dataset_info:")
    except ValueError as exc:
        raise CardMergeError("pool README lacks configs: or dataset_info:") from exc
    if not c < d:
        raise CardMergeError("pool README: configs: must precede dataset_info:")
    return fm[c + 1 : d], fm[d + 1 :]


def _only(lines: list[str], wanted: str, what: str) -> int:
    hits = [i for i, ln in enumerate(lines) if ln == wanted]
    if len(hits) != 1:
        raise CardMergeError(f"{what}: expected exactly one {wanted!r} line, found {len(hits)}")
    return hits[0]


def version_row(tag: str, date: str, rows: int, sources: int) -> str:
    return (
        f"| {tag} | {date} | Additive: one new configuration, `{CONFIG_ID}` ({rows:,} unlabelled "
        f"images from {sources} sources, T0/T1 licences only, `train`). Every v1.2.0 file is "
        "unchanged. |"
    )


def merge_card(hub: str, pool_readme: str, section: str, row: str) -> str:
    """The Hub README with the four pool insertions; see the module docstring."""
    configs, info = pool_blocks(pool_readme)
    if f"config_name: {CONFIG_ID}" in hub:
        raise CardMergeError(f"the Hub README already has the {CONFIG_ID} config")
    fm, end = front_matter(hub)
    lines = hub.split("\n")
    d = 1 + _only(fm, "dataset_info:", "front matter")
    if "configs:" not in fm[: d - 1]:
        raise CardMergeError("front matter: no configs: before dataset_info:")
    later = [ln for ln in lines[d + 1 : end] if _TOP_KEY.match(ln)]
    if later:
        raise CardMergeError(f"dataset_info: is not the last front-matter key (then {later[0]!r})")
    h = _only(lines, VERSIONS_HEADING, "card")
    header = next((i for i in range(h, len(lines)) if lines[i].startswith("| Version |")), None)
    if header is None:
        raise CardMergeError("the versions table (| Version | Date | Notes |) was not found")
    last = header
    while last + 1 < len(lines) and lines[last + 1].startswith("|"):
        last += 1
    if last == header:
        raise CardMergeError("the versions table has no rows")
    block = [*section.rstrip("\n").split("\n"), ""]
    out = [
        *lines[:d],
        *configs,
        *lines[d:end],
        *info,
        *lines[end:h],
        *block,
        *lines[h : last + 1],
        row,
        *lines[last + 1 :],
    ]
    return "\n".join(out)

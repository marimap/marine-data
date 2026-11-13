"""Per-record attribution for the pretrain-pool: creator, title, year, DOI, URL, licence URL.

The metadata tables carry one ``attribution`` string per record (a PANGAEA citation, a Dataverse
citation, a Zenodo creator list + title + DOI, an HF line). :func:`parse_attribution` splits it into
fields; :func:`record_attribution` fills what a string does not carry from the registry source, and
raises (never guesses) when creator, licence URL or URL stay empty. An explicit ``creator`` /
``title`` / ``year`` / ``doi`` / ``record_url`` column in a table wins over the parsed string."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

_DOI = re.compile(r"doi:\s*(10\.\d{4,9}/[^\s,;]+)", re.I)
_DOI_URL = re.compile(r"https?://(?:dx\.)?doi\.org/(10\.\d{4,9}/[^\s,;]+)", re.I)
# "Roelfsema, C M (2022): Title [dataset]. PANGAEA, https://doi.org/10.1594/PANGAEA.1, In: ..."
_PANGAEA = re.compile(
    r"^(?P<creator>.+?) \((?P<year>\d{4})\): (?P<title>.+?)(?: \[dataset\])?\. PANGAEA, "
    r"(?P<url>https?://\S+?)(?:,\s.*)?$",
    re.S,
)
# "Bilodeau, Silman, Schwartz (2021), Title, Harvard Dataverse, doi:10.7910/DVN/X, CC0 1.0"
_DATAVERSE = re.compile(
    r"^(?P<creator>.+?) \((?P<year>\d{4})\), (?P<title>.+), [^,]*Dataverse, doi:", re.S
)
# 'A B; C D; "Title"; doi:10.5281/zenodo.1'
_ZENODO = re.compile(r'^(?P<creator>[^"]+?);\s*"(?P<title>[^"]+)";\s*doi:', re.S)
# "wildflow, sweet-corals, doi:10.57967/hf/5162, CC-BY-4.0"
_HF = re.compile(r"^(?P<creator>[^,]+), (?P<title>[^,]+), doi:", re.S)


class AttributionError(ValueError):
    """A record cannot be attributed (null creator, licence URL or URL)."""


@dataclass(frozen=True)
class Attribution:
    creator: str | None
    title: str | None
    year: int | None
    doi: str | None
    url: str | None


def _clean(text: object) -> str | None:
    if text is None:
        return None
    out = re.sub(r"\s+", " ", str(text)).strip(" ;,")
    return out or None


def _doi_from(text: str) -> str | None:
    m = _DOI.search(text) or _DOI_URL.search(text)
    return m.group(1).rstrip(".") if m else None


def parse_attribution(text: object) -> Attribution:
    """Fields found in one attribution string; unknown fields are None (no guessing)."""
    s = _clean(text) or ""
    for pat in (_PANGAEA, _DATAVERSE, _ZENODO):
        m = pat.match(s)
        if m:
            g = m.groupdict()
            doi = _doi_from(g.get("url") or "") or _doi_from(s)
            return Attribution(
                _clean(g["creator"]),
                _clean(g["title"]),
                int(g["year"]) if g.get("year") else None,
                doi,
                f"https://doi.org/{doi}" if doi else _clean(g.get("url")),
            )
    doi = _doi_from(s)
    m = _HF.match(s)
    return Attribution(
        _clean(m["creator"]) if m else None,
        _clean(m["title"]) if m else None,
        None,
        doi,
        f"https://doi.org/{doi}" if doi else None,
    )


def source_creator(source: Any) -> str | None:
    """Source-level creator: ``rights_holder``, else the head of the citation (cut at ``et al.``,
    a year bracket, a bare ``X, Y, doi:`` pair or the DOI)."""
    held = _clean(getattr(source, "rights_holder", None))
    if held:
        return held
    cite = _clean(getattr(source, "citation", None)) or ""
    if " et al." in cite:
        return cite.split(" et al.")[0].strip() + " et al."
    if " (" in cite:
        return _clean(cite.split(" (")[0])
    m = _HF.match(cite)
    if m:
        return _clean(m["creator"])
    return _clean(re.split(r", doi|;", cite)[0])


def record_attribution(
    row: Mapping[str, Any], source: Any, table_row: Mapping[str, Any]
) -> dict[str, Any]:
    """Pool-row attribution fields for one record (see module doc); raises when incomplete."""
    got = parse_attribution(table_row.get("attribution"))
    pick = lambda col, parsed: _clean(table_row.get(col)) or parsed  # noqa: E731
    creator = pick("creator", got.creator) or source_creator(source)
    title = pick("title", got.title) or _clean(getattr(source, "name", None))
    doi = pick("doi", got.doi) or (
        f"10.1594/{table_row['dataset_id']}" if table_row.get("dataset_id") else None
    )
    year = table_row.get("year_published") or got.year
    url = pick("record_url", got.url) or (f"https://doi.org/{doi}" if doi else None)
    url = url or _clean(getattr(source, "homepage", None))
    licence_url = getattr(getattr(source, "licence", None), "url", None)
    out = {
        "creator": creator,
        "title": title,
        "doi": doi,
        "year": int(year) if year else None,
        "upstream_url": url,
        "license_url": _clean(licence_url),
    }
    missing = [k for k in ("creator", "upstream_url", "license_url") if not out[k]]
    if missing:
        raise AttributionError(
            f"{row.get('source_id')}/{row.get('id')}: attribution has no {', '.join(missing)}"
        )
    return out

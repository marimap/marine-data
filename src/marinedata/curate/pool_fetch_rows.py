"""Fetch rows for the selected pool rows (r13): the input table of ``pool fetch``.

One row per selected image: ``source_id, item_id, url, member, kind`` (see ``pool_fetch``).

* PANGAEA (a row with a ``dataset_id`` and a ``pangaea.de`` image url): ``kind=zip_stream``,
  ``url=https://download.pangaea.de/dataset/<numeric id>/allfiles.zip``, ``member`` = the image
  file's basename taken from the row url. ASSUMPTION: the entries of ``allfiles.zip`` are named
  like the image files in the url (``pool fetch`` also matches by unique basename, so a folder
  prefix inside the zip does not matter). A member the archive does not contain ends as
  ``not_in_zip`` at fetch time and is counted there, never dropped.
* ``member`` holds ``<zip>#<entry>`` (Belize on Dataverse): ``zip_member``, url = the zip.
* no url (NCRMP on HF tar shards; the shard url is resolved by the fetch plan): ``tar_member``
  with an empty url -- ``pool fetch`` will not accept it until a url is filled in.
* url ending ``.zip`` or ``/content`` (Zenodo zip file): ``zip_member``.
* otherwise ``file`` (HF resolve urls).
"""

from __future__ import annotations

import re
import urllib.parse
from collections import Counter
from collections.abc import Sequence
from typing import Any

import pyarrow as pa

PANGAEA_ZIP = "https://download.pangaea.de/dataset/{id}/allfiles.zip"
_DIGITS = re.compile(r"(\d+)$")
SCHEMA = ("source_id", "item_id", "url", "member", "kind")


def _pangaea(rec: dict[str, Any]) -> tuple[str, str, str] | None:
    url, ds = rec.get("url") or "", str(rec.get("dataset_id") or "")
    host = urllib.parse.urlsplit(url).hostname or ""
    m = _DIGITS.search(ds)
    if not (m and host.endswith("pangaea.de")):
        return None
    name = urllib.parse.unquote(urllib.parse.urlsplit(url).path.rsplit("/", 1)[-1])
    return PANGAEA_ZIP.format(id=m.group(1)), name, "zip_stream"


def fetch_row(rec: dict[str, Any]) -> dict[str, str]:
    url, member = rec.get("url") or "", rec.get("member") or ""
    hit = _pangaea(rec)
    if hit:
        url, member, kind = hit
    elif "#" in member:
        kind = "zip_member"
    elif not url:
        kind = "tar_member"
    elif url.endswith((".zip", "/content")):
        kind = "zip_member"
    else:
        kind = "file"
    return {
        "source_id": str(rec["source_id"]),
        "item_id": str(rec["id"]),
        "url": url,
        "member": member or str(rec["id"]),
        "kind": kind,
    }


def build_fetch_rows(table: pa.Table, selected: Sequence[bool]) -> pa.Table:
    """Rows of ``table`` whose ``selected`` flag is true, sorted by (source_id, item_id)."""
    cols = [
        c for c in ("id", "source_id", "url", "member", "dataset_id") if c in table.column_names
    ]
    recs = table.select(cols).to_pylist()
    rows = sorted(
        (fetch_row(r) for r, keep in zip(recs, selected, strict=True) if keep),
        key=lambda r: (r["source_id"], r["item_id"]),
    )
    return pa.table({k: pa.array([r[k] for r in rows], pa.string()) for k in SCHEMA})


def kind_counts(rows: pa.Table) -> dict[str, dict[str, int]]:
    out: dict[str, Counter[str]] = {}
    for s, k in zip(rows["source_id"].to_pylist(), rows["kind"].to_pylist(), strict=True):
        out.setdefault(s, Counter())[k] += 1
    return {s: dict(sorted(c.items())) for s, c in sorted(out.items())}

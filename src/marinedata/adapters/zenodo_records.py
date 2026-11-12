"""Zenodo records adapter (``adapter: zenodo-records``, pretrain-pool T3).

Enumerates many Zenodo records (not one): from ``params.records`` (inline list of ids / DOIs /
URLs), ``params.records_csv`` (URL of a CSV, e.g. Seatizen ``session_doi.csv``;
``params.csv_column`` names the id/DOI column, default the first), or ``params.community``
(community slug). A concept id resolves to its latest version. Per record the licence
(``metadata.license.id``), creators, DOI, title and file list are captured in :attr:`records`.

Licence gate (never silent): a record whose licence is not in ``params.allowed_licenses`` (the
spec's T0/T1 list, D9) is **refused with a recorded reason** in :attr:`refused` and none of its
files is listed, so no payload is ever requested. Listing only issues metadata GETs, so a dry run
makes no payload download. ``params.version`` is required.
"""

from __future__ import annotations

import csv
import io
import re
from collections.abc import Iterator
from typing import Any

from . import BaseAdapter, RemoteItem
from ._http import get_json, open_url

API = "https://zenodo.org/api"
_ID = re.compile(r"(?:zenodo[./]|records?/)?(\d{4,})\s*$", re.IGNORECASE)


def record_id(raw: str) -> str | None:
    """Numeric Zenodo record id from an id, ``10.5281/zenodo.N`` DOI or records URL."""
    m = _ID.search(str(raw).strip().rstrip("/"))
    return m.group(1) if m else None


class ZenodoRecordsAdapter(BaseAdapter):
    name = "zenodo-records"

    def __init__(self, params: Any) -> None:
        super().__init__(params)
        self.records: list[dict[str, Any]] = []
        self.refused: list[dict[str, str]] = []

    def resolve_version(self) -> str:
        if not self.params.get("version"):
            raise ValueError("zenodo-records adapter: params.version is required")
        return str(self.params["version"])

    def _allowed(self) -> set[str]:
        allowed = {str(x).lower() for x in self.params.get("allowed_licenses") or []}
        if not allowed:
            raise ValueError("zenodo-records adapter: params.allowed_licenses is required")
        return allowed

    def _csv_ids(self) -> list[str]:
        with open_url(str(self.params["records_csv"])) as resp:
            text = resp.read().decode("utf-8", errors="replace")
        col = self.params.get("csv_column")
        rows = list(csv.DictReader(io.StringIO(text)))
        out = []
        for row in rows:
            cell = row[col] if col else next(iter(row.values()), "")
            out.append(cell)
        return out

    def _community_ids(self) -> list[str]:
        url: str | None = (
            f"{API}/records?communities={self.params['community']}&size=100&sort=newest"
        )
        ids: list[str] = []
        while url:
            page: Any = get_json(url)
            ids += [str(h["id"]) for h in page.get("hits", {}).get("hits", [])]
            url = (page.get("links") or {}).get("next")
        return ids

    def _record_ids(self) -> list[str]:
        raw: list[str] = [str(r) for r in self.params.get("records") or []]
        if self.params.get("records_csv"):
            raw += self._csv_ids()
        if self.params.get("community"):
            raw += self._community_ids()
        seen: dict[str, None] = {}
        for r in raw:
            rid = record_id(r)
            if rid is None:
                self.refused.append({"record": str(r), "reason": "not a Zenodo record id/DOI"})
            else:
                seen.setdefault(rid)
        return sorted(seen)

    def _resolve(self, rid: str) -> dict[str, Any]:
        rec: Any = get_json(f"{API}/records/{rid}")
        if str(rec.get("conceptrecid", "")) == rid:  # a concept id: take the latest version
            rec = get_json(f"{API}/records/{rid}/versions/latest")
        return dict(rec)

    @staticmethod
    def _summary(rec: dict[str, Any]) -> dict[str, Any]:
        meta = rec.get("metadata") or {}
        lic = (meta.get("license") or {}).get("id")
        return {
            "record_id": str(rec.get("id")),
            "doi": rec.get("doi") or meta.get("doi"),
            "title": meta.get("title"),
            "license": str(lic).lower() if lic else None,
            "creators": [c.get("name") for c in meta.get("creators") or []],
            "files": [
                {
                    "key": f.get("key"),
                    "size": f.get("size"),
                    "checksum": f.get("checksum"),
                    "url": (f.get("links") or {}).get("self"),
                }
                for f in rec.get("files") or []
            ],
        }

    def licence_rows(self) -> list[dict[str, Any]]:
        """Per-record licence rows (dry run output): record, doi, licence, verdict, reason."""
        rows = [
            {
                "record": r["record_id"],
                "doi": r["doi"],
                "license": r["license"],
                "title": r["title"],
                "verdict": "accepted",
                "reason": "",
            }
            for r in self.records
        ]
        rows += [
            {"record": x["record"], "doi": x.get("doi"), "license": x.get("license"),
             "title": x.get("title"), "verdict": "refused", "reason": x["reason"]}
            for x in self.refused
        ]  # fmt: skip
        return sorted(rows, key=lambda r: str(r["record"]))

    def list_items(self) -> Iterator[RemoteItem]:
        allowed = self._allowed()
        self.records, self.refused = [], []
        for rid in self._record_ids():
            s = self._summary(self._resolve(rid))
            if s["license"] not in allowed:
                self.refused.append(
                    {
                        "record": s["record_id"],
                        "doi": s["doi"],
                        "title": s["title"],
                        "license": s["license"],
                        "reason": f"licence {s['license']!r} not in allowed {sorted(allowed)}",
                    }
                )
                continue
            self.records.append(s)
            for f in s["files"]:
                md5 = str(f["checksum"] or "")
                yield RemoteItem(
                    key=f"{s['record_id']}/{f['key']}",
                    url=f["url"] or f"{API}/records/{s['record_id']}/files/{f['key']}/content",
                    size=f["size"],
                    md5=md5.split(":", 1)[1] if md5.startswith("md5:") else None,
                )

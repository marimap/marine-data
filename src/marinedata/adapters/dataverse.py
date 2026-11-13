"""One Dataverse dataset through its native API (``adapter: dataverse``, r2a, D11).

* files: ``GET <endpoint>/api/datasets/:persistentId/versions/:latest/files?persistentId=<doi>``
  (paged with ``limit``/``offset`` until a short page);
* licence: ``GET .../versions/:latest?persistentId=<doi>`` -> ``data.license``
  (``name``/``uri``); citation from ``.../versions/:latest/citation``; the terms prose
  (``termsOfUse``, ``termsOfAccess``) is kept as evidence. A dataset with no machine licence gets
  an empty ``license`` so downstream gates fail closed;
* download: ``<endpoint>/api/access/datafile/<id>`` (``?format=original`` for ingested tabular
  files, so the staged bytes are the depositor's file). A restricted file is skipped and listed
  in ``self.skipped`` (reason per file), never silently dropped.

``remote_zip: true`` expands each ``.zip`` into one item per member read over HTTP Range. A server
that ignores Range (or answers a tar/other non-zip archive) is recorded in
``self.not_random_access`` as ``(file key, reason)`` and the archive is skipped: there is NO
whole-file download fallback. Every request goes through ``_http.open_url``, so the harvest
policy guard, rate limiter and generic User-Agent apply; the S3 host a 303 lands on needs its own
policy row (list it in ``harvest.policy_hosts``).
"""

from __future__ import annotations

import io
import json
import logging
import re
import threading
import urllib.parse
from collections.abc import Iterator
from pathlib import Path

from . import BaseAdapter, Fetched, RemoteItem, suffix_of
from ._http import HashingReader, open_url
from .remote_zip import NotRandomAccess, RemoteZip, RemoteZipError, open_remote_archive

log = logging.getLogger(__name__)
_PAGE = 500


def _persistent_id(doi: str) -> str:
    doi = doi.strip()
    return doi if doi.startswith(("doi:", "hdl:")) else f"doi:{doi}"


class DataverseAdapter(BaseAdapter):
    name = "dataverse"

    def __init__(self, params):  # type: ignore[no-untyped-def]
        super().__init__(params)
        self.skipped: list[tuple[str, str]] = []
        self.not_random_access: list[tuple[str, str]] = []
        self._zips: dict[str, RemoteZip] = {}
        self._members: dict[str, tuple[str, str]] = {}  # item key -> (zip key, member name)
        self._lock = threading.Lock()
        self._meta: tuple[tuple[str, str], ...] = ()

    @property
    def _endpoint(self) -> str:
        return str(self.params.get("endpoint", "https://dataverse.harvard.edu")).rstrip("/")

    @property
    def _pid(self) -> str:
        return _persistent_id(str(self.params["doi"]))

    def _api(self, path: str, **query: object) -> dict:
        q = urllib.parse.urlencode({"persistentId": self._pid, **query})
        url = f"{self._endpoint}/api/datasets/:persistentId/versions/:latest{path}?{q}"
        with open_url(url, headers={"Accept": "application/json"}) as resp:
            doc = json.loads(resp.read())
        if doc.get("status") != "OK":
            raise RuntimeError(f"{self.name}: {url} answered status {doc.get('status')!r}")
        return doc

    def resolve_version(self) -> str:
        data = self._api("")["data"]
        lic = data.get("license") or {}
        name = lic.get("name") if isinstance(lic, dict) else str(lic or "")
        uri = lic.get("uri") if isinstance(lic, dict) else None
        meta = {
            "license": name or "",
            "license_url": uri or "",
            "terms_of_use": str(data.get("termsOfUse") or ""),
            "terms_of_access": str(data.get("termsOfAccess") or ""),
            "citation": self._citation(),
            "dataset_id": self._pid,
        }
        self._meta = tuple(sorted((k, v) for k, v in meta.items() if v or k == "license"))
        return f"{data.get('versionNumber', '?')}.{data.get('versionMinorNumber', '?')}"

    def _citation(self) -> str:
        """``.../versions/:latest/citation`` (HTML anchor stripped); empty + a warning if absent."""
        try:
            msg = str(self._api("/citation")["data"]["message"])
        except (RuntimeError, KeyError, OSError, ValueError) as exc:
            log.warning("%s: no citation for %s (%s)", self.name, self._pid, type(exc).__name__)
            return ""
        return re.sub(r"<[^>]+>", "", msg).strip()

    def _files(self) -> Iterator[dict]:
        offset = 0
        while True:
            page = self._api("/files", limit=_PAGE, offset=offset)["data"]
            yield from page
            offset += len(page)
            if len(page) < _PAGE:
                return

    def _item(self, f: dict) -> RemoteItem:
        df = f["dataFile"]
        label = f.get("directoryLabel")
        key = f"{label}/{f['label']}" if label else str(f["label"])
        url = f"{self._endpoint}/api/access/datafile/{df['id']}"
        if df.get("originalFileFormat"):  # an ingested tabular file: fetch the depositor's bytes
            url += "?format=original"
        md5 = (
            (df.get("checksum") or {}).get("value")
            if (df.get("checksum") or {}).get("type") == "MD5"
            else df.get("md5")
        )
        return RemoteItem(
            key=key, url=url, size=df.get("filesize"), md5=md5 or None, meta=self._meta
        )

    def list_items(self) -> Iterator[RemoteItem]:
        if not self._meta:
            self.resolve_version()
        for f in self._files():
            if f.get("restricted"):
                self.skipped.append((str(f.get("label")), "restricted file (login required)"))
                continue
            item = self._item(f)
            if self.params.get("remote_zip") and suffix_of(item.key) == ".zip":
                yield from self._expand_zip(item)
            else:
                yield item

    def _expand_zip(self, item: RemoteItem) -> Iterator[RemoteItem]:
        try:
            rz = open_remote_archive(item.url).open()
        except NotRandomAccess as exc:
            self.not_random_access.append((item.key, str(exc)))
            log.warning("%s: %s not random-access (%s); skipped", self.name, item.key, exc)
            return
        except RemoteZipError as exc:  # RangeNotSupported, ZipFormatError ...
            self.not_random_access.append((item.key, f"{type(exc).__name__}: {exc}"))
            log.warning("%s: %s unreadable by Range (%s); skipped", self.name, item.key, exc)
            return
        self._zips[item.key] = rz
        for m in sorted(rz.members(), key=lambda m: m.name):
            if m.name.endswith("/") or "__MACOSX" in m.name:
                continue
            key = f"{item.key}#{m.name}"
            self._members[key] = (item.key, m.name)
            yield RemoteItem(key=key, url=item.url, size=m.size, meta=item.meta)

    def fetch(self, item: RemoteItem, tmp_dir: Path) -> Fetched:
        ref = self._members.get(item.key)
        if ref is None:
            return super().fetch(item, tmp_dir)
        zip_key, member = ref
        with self._lock:  # one archive reader, serialised
            data = self._zips[zip_key].read_member(member)
        return Fetched(item, stream=HashingReader(io.BytesIO(data)))


__all__ = ["DataverseAdapter"]

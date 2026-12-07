"""r2a: Dataverse native-API adapter: files, licence, downloads, remote-zip Range handling."""

from __future__ import annotations

import io
import json
import re
import zipfile
from email.message import Message

import pytest

from marinedata.adapters import (  # noqa: F401  # bind real open_url
    _http,
    dataverse,
    make_adapter,
    pangaea,
    pangaea_series,
)
from marinedata.adapters.remote_zip import NotRandomAccess, RemoteZip, open_remote_archive

CC0 = {"name": "CC0 1.0", "uri": "http://creativecommons.org/publicdomain/zero/1.0"}
BASE = "https://dv.example.org"
PID = "doi:10.7910/DVN/TEST"


def _zip_bytes() -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as z:
        z.writestr("d1/a.jpg", b"A" * 40)
        z.writestr("d1/b.jpg", b"B" * 50)
        z.writestr("__MACOSX/x", b"junk")
    return buf.getvalue()


ZIP = _zip_bytes()


class _Resp(io.BytesIO):
    def __init__(self, body: bytes, status: int = 200, headers: dict[str, str] | None = None):
        super().__init__(body)
        self.status = status
        self.headers = Message()
        for k, v in (headers or {}).items():
            self.headers[k] = v

    def getcode(self) -> int:
        return self.status


def _file(i: int, label: str, *, restricted=False, directory=None, tabular=False, md5="abc"):
    df = {"id": i, "filename": label, "filesize": 10 + i, "checksum": {"type": "MD5", "value": md5}}
    if tabular:
        df["originalFileFormat"] = "text/csv"
    out = {"label": label, "restricted": restricted, "dataFile": df}
    return {**out, "directoryLabel": directory} if directory else out


def _server(monkeypatch, files, *, license_=None, honour_range=True, page=500):
    make_adapter(
        "dataverse", {"doi": "x"}
    )  # imports every adapter module BEFORE open_url is patched
    calls: list[str] = []
    version = {
        "status": "OK",
        "data": {
            "versionNumber": 2,
            "versionMinorNumber": 1,
            "license": CC0 if license_ is None else license_,
            "termsOfUse": "",
        },
    }

    def open_url(url, *, headers=None, **kw):
        calls.append(url)
        if "/versions/:latest/files" in url:
            offset = int(re.search(r"offset=(\d+)", url).group(1))
            return _Resp(
                json.dumps({"status": "OK", "data": files[offset : offset + page]}).encode()
            )
        if "/versions/:latest/citation" in url:
            msg = 'Doe, J, 2021, "T", <a href="https://doi.org/x">https://doi.org/x</a>, V2'
            return _Resp(json.dumps({"status": "OK", "data": {"message": msg}}).encode())
        if "/versions/:latest" in url:
            return _Resp(json.dumps(version).encode())
        if "/api/access/datafile/" in url:
            rng = (headers or {}).get("Range")
            if rng is None:
                return _Resp(ZIP)
            if not honour_range:
                return _Resp(ZIP, 200)
            suffix = re.fullmatch(r"bytes=-(\d+)", rng)
            if suffix:
                a, b = max(len(ZIP) - int(suffix.group(1)), 0), len(ZIP) - 1
            else:
                a, b = (int(x) for x in re.fullmatch(r"bytes=(\d+)-(\d+)", rng).groups())
                b = min(b, len(ZIP) - 1)
            return _Resp(ZIP[a : b + 1], 206, {"Content-Range": f"bytes {a}-{b}/{len(ZIP)}"})
        raise AssertionError(url)

    monkeypatch.setattr(_http, "open_url", open_url)
    monkeypatch.setattr("marinedata.adapters.dataverse.open_url", open_url)
    return calls


def _adapter(**params):
    return make_adapter("dataverse", {"endpoint": BASE, "doi": "10.7910/DVN/TEST"} | params)


def test_enumerates_files_with_licence_md5_and_original_format_for_tabular(monkeypatch):
    calls = _server(
        monkeypatch,
        [
            _file(1, "a.jpg", directory="dep1"),
            _file(2, "table.csv", tabular=True),
            _file(3, "secret.jpg", restricted=True),
        ],
    )
    adapter = _adapter()
    assert adapter.resolve_version() == "2.1"
    items = list(adapter.list_items())
    assert [i.key for i in items] == ["dep1/a.jpg", "table.csv"]
    assert items[0].url == f"{BASE}/api/access/datafile/1" and items[0].md5 == "abc"
    assert items[1].url.endswith("/api/access/datafile/2?format=original")
    meta = dict(items[0].meta)
    assert meta["license"] == "CC0 1.0" and meta["license_url"].startswith("http://creativecommons")
    assert meta["dataset_id"] == PID
    assert meta["citation"] == 'Doe, J, 2021, "T", https://doi.org/x, V2'
    assert adapter.skipped == [("secret.jpg", "restricted file (login required)")]
    assert all(f"persistentId={PID.replace(':', '%3A').replace('/', '%2F')}" in c for c in calls)


def test_listing_pages_until_a_short_page(monkeypatch):
    files = [_file(i, f"f{i}.jpg") for i in range(1, 8)]
    _server(monkeypatch, files, page=3)
    monkeypatch.setattr("marinedata.adapters.dataverse._PAGE", 3)
    assert len(list(_adapter().list_items())) == 7


def test_missing_machine_licence_yields_empty_license_for_the_gate(monkeypatch):
    _server(monkeypatch, [_file(1, "a.jpg")], license_={})
    item = next(iter(_adapter().list_items()))
    assert dict(item.meta)["license"] == ""


def test_zip_with_range_expands_to_members_and_fetches_bytes(monkeypatch, tmp_path):
    _server(monkeypatch, [_file(9, "set.zip")])
    adapter = _adapter(remote_zip=True)
    items = list(adapter.list_items())
    assert [i.key for i in items] == ["set.zip#d1/a.jpg", "set.zip#d1/b.jpg"]  # no __MACOSX
    assert items[0].size == 40 and dict(items[0].meta)["license"] == "CC0 1.0"
    assert adapter.not_random_access == []
    fetched = adapter.fetch(items[1], tmp_path)
    assert fetched.stream.read() == b"B" * 50


def test_zip_without_range_is_marked_not_random_access_and_never_downloaded(monkeypatch):
    calls = _server(monkeypatch, [_file(9, "set.zip"), _file(10, "n.jpg")], honour_range=False)
    adapter = _adapter(remote_zip=True)
    items = list(adapter.list_items())
    assert [i.key for i in items] == ["n.jpg"]
    [(key, reason)] = adapter.not_random_access
    assert key == "set.zip" and "Range" in reason and "full download" in reason
    assert [c for c in calls if "/api/access/datafile/" in c]  # the Range probe happened


def test_tar_is_marked_not_random_access(monkeypatch):
    _server(monkeypatch, [_file(9, "set.tar.gz")])
    adapter = _adapter(remote_zip=True)
    # tar is not expanded by the zip path at all: staged whole as a normal item
    assert [i.key for i in adapter.list_items()] == ["set.tar.gz"]
    with pytest.raises(NotRandomAccess):
        open_remote_archive(f"{BASE}/api/access/datafile/9.tar.gz")


def test_remote_zip_class_rejects_a_200_to_range(monkeypatch):
    _server(monkeypatch, [], honour_range=False)
    with pytest.raises(Exception, match="Range"):
        RemoteZip(f"{BASE}/api/access/datafile/9").open()


def test_failed_status_raises(monkeypatch):
    def open_url(url, **kw):
        return _Resp(b'{"status": "ERROR", "message": "nope"}')

    monkeypatch.setattr("marinedata.adapters.dataverse.open_url", open_url)
    with pytest.raises(RuntimeError, match="status"):
        _adapter().resolve_version()

"""r2a: PANGAEA adapter provenance (licence, citation) and bearer-token hygiene. Offline."""

from __future__ import annotations

import io
import json
import logging
import urllib.error
from email.message import Message
from pathlib import Path

import pytest

from marinedata.adapters import _http, make_adapter
from marinedata.adapters._auth import TOKEN_ENV, PangaeaAuth, TokenMissing, is_pangaea_host
from marinedata.adapters.pangaea import parse_header

FIXTURE = Path(__file__).parent / "fixtures" / "api" / "pangaea_953063_head.tab"
TOKEN = "s3cr3t-pangaea-token-0123456789"


class _Resp(io.BytesIO):
    def __init__(self, body: bytes, headers: dict[str, str] | None = None) -> None:
        super().__init__(body)
        self.headers = Message()
        for k, v in (headers or {}).items():
            self.headers[k] = v
        self.status = 200

    def geturl(self) -> str:
        return ""


@pytest.fixture
def wire(monkeypatch):
    """Patch the urlopen seam; record (url, headers) per request. ``routes``: url -> body|exc."""
    seen: list[tuple[str, dict[str, str]]] = []
    routes: dict[str, object] = {}

    def urlopen(req, timeout=None):
        seen.append((req.full_url, {k.lower(): v for k, v in req.header_items()}))
        target = routes[req.full_url.split("?")[0]]
        if isinstance(target, Exception):
            raise target
        return _Resp(target)

    monkeypatch.setattr("urllib.request.urlopen", urlopen)
    monkeypatch.setattr(_http, "_HARVEST_GUARD", None)
    yield seen, routes
    _http.set_auth_provider(None)


@pytest.fixture
def token_file(tmp_path, monkeypatch):
    p = tmp_path / "pangaea.token"
    p.write_text(TOKEN + "\n")
    monkeypatch.setenv(TOKEN_ENV, str(p))
    return p


def _adapter(**params):
    return make_adapter(
        "pangaea",
        {"doi": "10.1594/PANGAEA.953063", "download_base": "https://download.pangaea.de/dataset"}
        | params,
    )


def test_header_licence_and_citation_parsed_from_real_preamble():
    meta = parse_header(FIXTURE.read_text().splitlines())
    assert meta["license"] == "Creative Commons Attribution 4.0 International (CC-BY-4.0)"
    assert meta["license_url"] == "https://creativecommons.org/licenses/by/4.0/"
    assert meta["citation"].startswith("Roelfsema, Christiaan M")
    assert "provide the following information to the authours" in meta["comment"]


def test_enumeration_emits_one_item_per_image_with_dataset_provenance(wire):
    _seen, routes = wire
    routes["https://doi.pangaea.de/10.1594/PANGAEA.953063"] = FIXTURE.read_bytes()
    adapter = _adapter()
    assert adapter.resolve_version() == "PANGAEA.953063"
    items = list(adapter.list_items())
    assert len(items) == 2  # the repeated row is deduped
    assert items[0].url.startswith("https://download.pangaea.de/dataset/953063/files/")
    meta = dict(items[0].meta)
    assert meta["dataset_id"] == "PANGAEA.953063"
    assert meta["license_url"] == "https://creativecommons.org/licenses/by/4.0/"
    assert "Roelfsema" in meta["citation"]


def test_anonymous_by_default_no_authorization_header(wire, token_file):
    seen, routes = wire
    routes["https://doi.pangaea.de/10.1594/PANGAEA.953063"] = FIXTURE.read_bytes()
    list(_adapter().list_items())
    assert all("authorization" not in h for _, h in seen)


def test_token_sent_only_to_pangaea_hosts_and_dropped_on_foreign_redirect(wire, token_file):
    seen, routes = wire
    hdrs = Message()
    hdrs["Location"] = "https://files.example.net/x.jpg"
    routes["https://download.pangaea.de/dataset/953063/files/a.jpg"] = urllib.error.HTTPError(
        "u", 302, "Found", hdrs, None
    )
    routes["https://files.example.net/x.jpg"] = b"jpg"
    routes["https://doi.pangaea.de/10.1594/PANGAEA.953063"] = FIXTURE.read_bytes()
    adapter = _adapter(auth="token")
    list(adapter.list_items())
    _http.open_url("https://download.pangaea.de/dataset/953063/files/a.jpg").close()
    by_host = {url.split("/")[2]: h for url, h in seen}
    assert by_host["doi.pangaea.de"]["authorization"] == f"Bearer {TOKEN}"
    assert by_host["download.pangaea.de"]["authorization"] == f"Bearer {TOKEN}"
    assert "authorization" not in by_host["files.example.net"]


def test_token_never_in_items_repr_logs_or_exceptions(wire, token_file, caplog):
    _seen, routes = wire
    routes["https://doi.pangaea.de/10.1594/PANGAEA.953063"] = FIXTURE.read_bytes()
    caplog.set_level(logging.DEBUG)
    adapter = _adapter(auth="token")
    items = list(adapter.list_items())
    blob = "\n".join(
        [
            repr(items),
            json.dumps([dict(i.meta) for i in items]),
            repr(adapter),
            repr(adapter.params),
        ]
        + [r.getMessage() for r in caplog.records]
        + [repr(_http._AUTH_PROVIDER), str(_http._AUTH_PROVIDER)]
    )
    assert TOKEN not in blob
    missing = token_file.with_name("nope.token")
    with pytest.raises(TokenMissing) as exc:
        PangaeaAuth(missing)
    assert TOKEN not in str(exc.value) and str(missing) in str(exc.value)


def test_empty_token_file_raises_and_bad_auth_mode_is_rejected(tmp_path, monkeypatch):
    empty = tmp_path / "t"
    empty.write_text("\n")
    with pytest.raises(TokenMissing):
        PangaeaAuth(empty)
    with pytest.raises(ValueError, match="auth must be"):
        _adapter(auth="basic").resolve_version()


def test_caller_supplied_authorization_header_is_still_refused():
    with pytest.raises(ValueError, match="anonymous-only"):
        _http.open_url("https://doi.pangaea.de/x", headers={"Authorization": "Bearer x"})


def test_host_matcher_is_strict():
    assert is_pangaea_host("hs.pangaea.de") and is_pangaea_host("PANGAEA.de")
    assert not is_pangaea_host("pangaea.de.evil.net") and not is_pangaea_host("notpangaea.de")


def test_series_children_carry_their_own_licence(wire):
    _seen, routes = wire
    parent = b'{"totalCount": 1, "results": [{"URI": "doi:10.1594/PANGAEA.953063"}]}'
    routes["https://www.pangaea.de/advanced/search.php"] = parent
    routes["https://doi.pangaea.de/10.1594/PANGAEA.953063"] = FIXTURE.read_bytes()
    adapter = make_adapter(
        "pangaea-series",
        {"doi": "10.1594/PANGAEA.877578", "download_base": "https://download.pangaea.de/dataset"},
    )
    items = list(adapter.list_items())
    assert len(items) == 2 and items[0].key.startswith("953063/")
    assert dict(items[0].meta)["dataset_id"] == "PANGAEA.953063"


def test_series_also_reads_extra_dataset_after_the_collection_children(wire):
    _seen, routes = wire
    routes["https://www.pangaea.de/advanced/search.php"] = b'{"totalCount": 0, "results": []}'
    routes["https://doi.pangaea.de/10.1594/PANGAEA.877578"] = FIXTURE.read_bytes()
    routes["https://doi.pangaea.de/10.1594/PANGAEA.953063"] = FIXTURE.read_bytes()
    adapter = make_adapter(
        "pangaea-series",
        {
            "doi": "10.1594/PANGAEA.877578",
            "also": ["953063"],
            "download_base": "https://download.pangaea.de/dataset",
        },
    )
    keys = [i.key for i in adapter.list_items()]
    assert len(keys) == len(set(keys)) and any(k.startswith("953063/") for k in keys)
    assert any(not k.startswith("953063/") for k in keys), "the named plain dataset is read too"

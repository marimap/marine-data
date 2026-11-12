"""T3: zenodo-records adapter + header/meta policy gaps. Mocked HTTP only."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from _mock_http import FIXTURES, install

from marinedata.adapters import _http, make_adapter
from marinedata.harvest.config import load_config
from marinedata.harvest.enforce import install_for_spec
from marinedata.harvest.policy import (
    RESERVED,
    FetchResult,
    HarvestRefused,
    PolicyMissing,
    evaluate_host,
    html_tdm_reserved,
    load_rows,
    save_rows,
)

ZX = FIXTURES / "zenodo"
RECS = json.loads((ZX / "records.json").read_text())
CSV_URL = "https://example.org/session_doi.csv"
API = "https://zenodo.org/api/records"


def routes() -> dict:
    return {
        CSV_URL: (ZX / "session_doi.csv").read_bytes(),
        f"{API}/1001": json.dumps(RECS["1001"]).encode(),
        f"{API}/2000": json.dumps(RECS["2000"]).encode(),
        f"{API}/2000/versions/latest": json.dumps(RECS["2000_latest"]).encode(),
        f"{API}/3003": json.dumps(RECS["3003"]).encode(),
    }


PARAMS = {
    "version": "2026-11",
    "records_csv": CSV_URL,
    "csv_column": "doi",
    "allowed_licenses": ["CC-BY-4.0", "cc0-1.0"],
}


@pytest.fixture(autouse=True)
def _clear_hooks():
    yield
    _http.set_harvest_hooks(None, None)


def test_enumerates_csv_concept_to_latest_and_refuses_nc(monkeypatch) -> None:
    calls = install(monkeypatch, routes())
    ad = make_adapter("zenodo-records", PARAMS)
    items = list(ad.list_items())
    assert [i.key for i in items] == ["1001/a.jpg", "1001/meta.txt", "2002/new.jpg"]
    assert items[0].md5 == "ab" * 16 and items[0].size == 10
    # concept 2000 resolved to its latest version 2002 (licence cc0-1.0 is allowed)
    assert f"{API}/2000/versions/latest" in calls
    rec = {r["record_id"]: r for r in ad.records}
    assert rec["1001"]["license"] == "cc-by-4.0" and rec["1001"]["creators"] == ["A. Diver"]
    assert rec["1001"]["doi"] == "10.5281/zenodo.1001" and rec["1001"]["title"] == "rec 1001"
    # cc-by-nc record refused with a recorded reason, never listed
    assert [r["record"] for r in ad.refused] == ["3003"]
    assert "cc-by-nc-4.0" in ad.refused[0]["reason"]
    assert not any("nc.jpg" in i.key for i in items)


def test_dry_run_listing_makes_no_payload_get(monkeypatch) -> None:
    calls = install(monkeypatch, routes())
    ad = make_adapter("zenodo-records", PARAMS)
    list(ad.enumerate())
    rows = ad.licence_rows()
    assert [(r["record"], r["verdict"]) for r in rows] == [
        ("1001", "accepted"),
        ("2002", "accepted"),
        ("3003", "refused"),
    ]
    assert not any("/files/" in u for u in calls), calls


def test_requires_allowed_licences_and_version(monkeypatch) -> None:
    install(monkeypatch, routes())
    with pytest.raises(ValueError, match="allowed_licenses"):
        list(make_adapter("zenodo-records", {**PARAMS, "allowed_licenses": []}).list_items())
    with pytest.raises(ValueError, match="version"):
        make_adapter("zenodo-records", {"records": [1001]}).resolve_version()


def test_policy_gate_blocks_host_without_row(monkeypatch, tmp_path: Path) -> None:
    calls = install(monkeypatch, routes())
    _policy(tmp_path, "example.org")  # the CSV host has a row; zenodo.org does not
    spec = SimpleNamespace(id="zr", access_class="open", harvest={"rate_limit_rps": 1000})
    install_for_spec(spec, tmp_path, [SimpleNamespace(url=CSV_URL)])
    with pytest.raises(PolicyMissing, match=r"zenodo\.org"):
        list(make_adapter("zenodo-records", PARAMS).list_items())
    assert not any(u.startswith(API) for u in calls)


def _policy(tmp_path: Path, host: str, **fetch_kw):
    def fetch(url: str) -> FetchResult:
        if url.endswith("/robots.txt") or url.endswith("tdmrep.json"):
            return FetchResult(404)
        return fetch_kw.get("landing", FetchResult(404))

    row = evaluate_host(host, fetch, load_config(), now="2026-11-12T00:00:00Z")
    save_rows(tmp_path / "harvest-policy.json", [row])
    return row


def test_reserved_header_mid_run_stops_the_host(monkeypatch, tmp_path: Path) -> None:
    _policy(tmp_path, "zenodo.org")
    r = routes()
    r[f"{API}/1001"] = (json.dumps(RECS["1001"]).encode(), {"X-Robots-Tag": "noai"})
    calls = install(monkeypatch, r)
    spec = SimpleNamespace(id="zr", access_class="open", harvest={"rate_limit_rps": 1000})
    install_for_spec(spec, tmp_path, [SimpleNamespace(url=f"{API}/1001")])
    ad = make_adapter("zenodo-records", {**PARAMS, "records": [1001, 3003]})
    ad.params.pop("records_csv")
    with pytest.raises(HarvestRefused, match="D8"):
        list(ad.list_items())
    n = len(calls)
    with pytest.raises(HarvestRefused):  # host now reserved: further fetches refused up front
        _http.open_url(f"{API}/3003")
    assert len(calls) == n  # no new request went out
    assert load_rows(tmp_path / "harvest-policy.json")["zenodo.org"].verdict == RESERVED


def test_tdm_reservation_header_also_flips(monkeypatch, tmp_path: Path) -> None:
    _policy(tmp_path, "zenodo.org")
    r = routes()
    r[f"{API}/1001"] = (b"{}", {"tdm-reservation": "1"})
    install(monkeypatch, r)
    spec = SimpleNamespace(id="zr", access_class="open", harvest={"rate_limit_rps": 1000})
    install_for_spec(spec, tmp_path, [SimpleNamespace(url=f"{API}/1001")])
    with pytest.raises(HarvestRefused):
        _http.open_url(f"{API}/1001")


def test_meta_tdm_reservation_marks_host_reserved(tmp_path: Path) -> None:
    html = b'<html><head><META content="1" NAME="tdm-reservation"></head></html>'
    assert html_tdm_reserved(html)
    assert not html_tdm_reserved(b'<meta name="tdm-reservation" content="0">')
    assert not html_tdm_reserved(b'<meta name="robots" content="1">')
    row = _policy(tmp_path, "pages.example", landing=FetchResult(200, {}, html))
    assert row.verdict == RESERVED and "tdm-reservation" in " ".join(row.reasons)
    ok = _policy(tmp_path, "open.example", landing=FetchResult(200, {}, b"<html></html>"))
    assert ok.verdict == "allowed"

"""T11: http-index globs, ScienceBase item JSON and the licence-evidence rule. Mocked HTTP."""

from __future__ import annotations

import pytest
from _mock_http import FIXTURES, install

from marinedata.adapters import make_adapter
from marinedata.adapters.http_index import LicenceRefused

HX = FIXTURES / "http_index"
SB = "https://www.sciencebase.gov/catalog/item/abc?format=json"
NCEI = "https://www.ncei.noaa.gov/data/acc/0001/"


def keys(params: dict) -> list[str]:
    return sorted(i.key for i in make_adapter("http-index", params).enumerate())


def test_sciencebase_item_json_with_include_glob(monkeypatch) -> None:
    install(monkeypatch, {SB: (HX / "sciencebase_item.json").read_bytes()})
    base = {"version": "v1", "item_json_url": SB}
    assert keys({**base, "include": ["reef_*.jpg"]}) == ["reef_01.jpg", "reef_02.jpg"]
    items = list(make_adapter("http-index", base).list_items())
    assert items[0].md5 == "d41d8cd98f00b204e9800998ecf8427e" and items[0].size == 11
    assert items[1].url.endswith("reef_02.jpg")  # downloadUri fallback


def test_ncei_listing_globs_and_depth(monkeypatch) -> None:
    install(
        monkeypatch,
        {
            NCEI: (HX / "ncei_listing.html").read_bytes(),
            NCEI + "sub/": (HX / "ncei_sub.html").read_bytes(),
        },
    )
    base = {"version": "v1", "index_url": NCEI}
    assert keys({**base, "include": ["*.jpg"]}) == ["deep.jpg", "img_a.jpg"]
    assert keys({**base, "include": ["*.jpg"], "depth": 0}) == ["img_a.jpg"]
    assert keys({**base, "exclude": ["img_b*"]}) == ["deep.jpg", "img_a.jpg"]


def test_us_gov_public_domain_needs_evidence_url(monkeypatch) -> None:
    install(monkeypatch, {SB: (HX / "sciencebase_item.json").read_bytes()})
    base = {"version": "v1", "item_json_url": SB}
    with pytest.raises(LicenceRefused, match="evidence_url"):
        keys({**base, "license": {"id": "US-Gov-Public-Domain"}})
    ok = {"id": "us-gov-public-domain", "evidence_url": "https://www.usgs.gov/copyright"}
    assert len(keys({**base, "license": ok})) == 2  # readme.pdf is not an ingestible suffix
    with pytest.raises(LicenceRefused, match="required"):
        keys({**base, "require_license": True})

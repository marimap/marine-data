"""r14: PANGAEA stop rule -- the first zip_stream archive tests the basename assumption."""

from __future__ import annotations

from marinedata.pool_fetch import FetchRow, fetch_source
from tests.test_pool_fetch_zipstream import Site, status, zip_bytes
from tests.test_pool_fetch_zipstream import make_site as make_site
from tests.test_pool_fetch_zipstream import rows as stream_rows

NOSLEEP = {"sleep": lambda _: None}


def _two_archives(site: Site, first_names: list[str]) -> list[FetchRow]:
    return stream_rows(site, "/1/allfiles.zip", first_names) + stream_rows(
        site, "/2/allfiles.zip", ["b.jpg"]
    )


def test_pangaea_stop_rule_stops_after_first_dataset_with_reason(make_site, tmp_path):
    za = zip_bytes({"a.jpg": b"a" * 300}, descriptor=True)
    zb = zip_bytes({"b.jpg": b"b" * 300}, descriptor=True)
    site = make_site({"/1/allfiles.zip": za, "/2/allfiles.zip": zb})
    rs = _two_archives(site, ["a.jpg"] + [f"m{i}.jpg" for i in range(3)])  # 3 of 4 missing
    s = fetch_source("pangaea-x", rs, tmp_path, 10**7, stream_max_missing=0.10, **NOSLEEP)
    st = status(tmp_path)
    assert s["not_in_zip"] == 3 and s["failed"] == 1 and len(site.hits) == 1
    assert st["/2/allfiles.zip:b.jpg"]["excluded_reason"].startswith(
        "stream_basename_assumption_failed: 3/4 rows not_in_zip"
    )


def test_pangaea_stop_rule_continues_when_misses_are_within_the_share(make_site, tmp_path):
    za = zip_bytes({f"a{i}.jpg": b"a" * 300 for i in range(10)}, descriptor=True)
    zb = zip_bytes({"b.jpg": b"b" * 300}, descriptor=True)
    site = make_site({"/1/allfiles.zip": za, "/2/allfiles.zip": zb})
    rs = _two_archives(site, [f"a{i}.jpg" for i in range(10)])  # 0 missing of 10
    s = fetch_source("pangaea-x", rs, tmp_path, 10**7, stream_max_missing=0.10, **NOSLEEP)
    assert (s["fetched"], s["failed"]) == (11, 0) and len(site.hits) == 2

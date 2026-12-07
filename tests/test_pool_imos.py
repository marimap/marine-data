"""IMOS AUV pool source (r34): selection, ranking, nav parsing, S3 client pacing. Offline."""

from __future__ import annotations

import io
import urllib.error

import pytest

from marinedata.pool_imos_manifest import (
    Frame,
    camera_of,
    parse_nav,
    preferred_camera,
    rank_frames,
    select_dive_frames,
    summary_rows,
    timestamp_of,
    truncate_at,
    van_der_corput_order,
    with_nav,
)
from marinedata.pool_imos_s3 import BASE, S3Client, Throttled

D = "IMOS/AUV/GBR201107/r1/i1_{}/"


def _keys(tag: str, n: int, cams=("LC16", "RC16")) -> list[tuple[str, int]]:
    return [
        (f"{D.format(tag)}PR_20110717_{100000 + i:06d}_{i:03d}_{c}.tif", 1000 + i)
        for i in range(n)
        for c in cams
    ]


def test_camera_and_timestamp() -> None:
    k = "a/PR_20110717_033255_146_LC16.tif"
    assert camera_of(k) == "LC16"
    assert timestamp_of(k) == "2011-07-17T03:32:55"
    assert preferred_camera(["RC16", "LC16", "LM16"]) == "LC16"
    assert preferred_camera(["RC16", "RM16"]) == "RC16"
    assert preferred_camera([None, None]) is None


def test_subsample_preferred_and_left_colour_only() -> None:
    fs = select_dive_frames(
        "C", "r1", {"subsample20": _keys("subsample20", 5), "gtif": _keys("gtif", 100)}
    )
    assert len(fs) == 5 and {f.source_dir for f in fs} == {"subsample20"}
    assert {f.camera for f in fs} == {"LC16"}


def test_gtif_every_20th_when_no_subsample() -> None:
    fs = select_dive_frames("C", "r1", {"gtif": _keys("gtif", 100)})
    assert len(fs) == 5 and fs[0].timestamp < fs[-1].timestamp
    assert [f.key for f in fs][1].endswith("_020_LC16.tif")


def test_nav_parse_and_attach() -> None:
    text = (
        "NOTE: x\nDive origin\n\nyear,month,day,hour,minute,second,local_north,local_east,depth,"
        "latitude,longitude,roll,pitch,heading,altitude,leftimage,rightimage,label\n"
        "2011,7,17,3,32,55,1,2,9.5,-18.85,146.79,0,0,0,2,PR_20110717_100000_000_LC16.tif,x,0\n"
    )
    nav = parse_nav(text)
    assert nav == {"PR_20110717_100000_000_LC16.tif": (-18.85, 146.79, 9.5)}
    fs = with_nav(select_dive_frames("C", "r1", {"subsample20": _keys("subsample20", 2)}), nav)
    assert (fs[0].lat, fs[0].depth_m) == (-18.85, 9.5) and fs[1].lat is None
    assert parse_nav("no header here") == {}


def test_van_der_corput_prefixes_spread() -> None:
    order = van_der_corput_order(10)
    assert sorted(order) == list(range(10)) and order[:2] == [0, 8]


def _f(c: str, d: str, i: int, size: int = 100) -> Frame:
    return Frame(
        f"k/{c}/{d}/{i:03d}", size, c, d, f"2020-01-01T00:00:{i:02d}", "subsample20", "LC16"
    )


def test_rank_round_robin_covers_campaigns_and_dives() -> None:
    frames = [_f("A", d, i) for d in ("d1", "d2") for i in range(8)] + [
        _f("B", "d1", i) for i in range(3)
    ]
    ranked = rank_frames(frames)
    assert len(ranked) == 19 and ranked == rank_frames(list(reversed(frames)))
    assert {f.campaign for f in ranked[:2]} == {"A", "B"}
    assert {(f.campaign, f.dive) for f in ranked[:4]} == {("A", "d1"), ("A", "d2"), ("B", "d1")}
    assert ranked[0].key.endswith("A/d1/000")


def test_truncate_and_summary() -> None:
    ranked = rank_frames([_f("A", "d1", i, 100) for i in range(10)])
    cut = truncate_at(ranked, 350)
    assert len(cut) == 3
    rows = summary_rows(cut, ranked)
    assert rows[0]["frames"] == 3 and rows[0]["frames_before_cap"] == 10
    assert rows[-1]["name"] == "all"


class _Resp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_client_paces_lists_and_refuses_other_hosts() -> None:
    now = [0.0]
    sleeps: list[float] = []

    def sleep(s: float) -> None:
        sleeps.append(s)
        now[0] += s

    body = (
        b"<ListBucketResult><Contents><Key>a&amp;b.tif</Key><Size>5</Size></Contents>"
        b"<CommonPrefixes><Prefix>p/</Prefix></CommonPrefixes></ListBucketResult>"
    )
    c = S3Client(clock=lambda: now[0], sleep=sleep, opener=lambda req, timeout: _Resp(body))
    assert c.list_all("x/", "/") == ([("a&b.tif", 5)], ["p/"])
    c.get("?list-type=2")
    assert c.requests == 2 and sum(sleeps) == pytest.approx(0.25)
    with pytest.raises(ValueError):
        c.get("https://example.org/x")
    assert BASE.endswith("amazonaws.com")


def test_client_stops_on_repeated_throttle() -> None:
    def deny(req, timeout):
        raise urllib.error.HTTPError(req.full_url, 503, "slow", {}, None)

    c = S3Client(clock=lambda: 0.0, sleep=lambda s: None, opener=deny)
    with pytest.raises(Throttled):
        c.get("?x")
    assert c.requests == 4

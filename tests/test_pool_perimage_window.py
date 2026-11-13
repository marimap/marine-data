"""r19: recall window for the per-image PANGAEA fetch (mocked, no network)."""

from __future__ import annotations

from itertools import pairwise

from marinedata.pool_fetch import UNAVAILABLE_REASON, StatusLog
from marinedata.pool_fetch_perimage import fetch_perimage, perimage_rows
from tests.test_pool_perimage import SRC, Clock, FakeHttp, sel, urls_for

DS = ["877551", "877552", "877553"]


def go(rows, tmp_path, plan, window, retry_after="2", **kw):
    clock = Clock()
    http = FakeHttp(plan, retry_after=retry_after)
    s = fetch_perimage(
        SRC,
        rows,
        tmp_path,
        10**9,
        http_module=http,
        sleep=clock.sleep,
        clock=clock.now,
        recall_window=window,
        **{"revisit_after": 60.0, **kw},
    )
    return s, http, clock


def rows_of(n):
    return perimage_rows(sel(n), urls_for(sel(n)), DS)


def test_window_zero_is_the_sequential_behaviour(tmp_path):
    rs = rows_of(1)
    s, http, _ = go(rs, tmp_path, {rs[0].url: [503]}, 0)
    assert s["fetched"] == 3 and "window" not in s
    assert http.calls[:2] == [rs[0].url, rs[0].url]  # same file retried at once


def test_503_row_is_parked_and_the_next_row_is_asked_for(tmp_path):
    rs = rows_of(1)
    s, http, _ = go(rs, tmp_path, {rs[0].url: [503]}, 5)
    assert http.calls[:3] == [rs[0].url, rs[1].url, rs[2].url]
    assert http.calls[3] == rs[0].url and s["fetched"] == 3
    assert s["window"]["throttled"] == 1 and s["window"]["ok"] == 3


def test_revisit_waits_at_least_60_seconds_and_is_measured(tmp_path):
    rs = rows_of(1)
    s, _, clock = go(rs, tmp_path, {rs[0].url: [503]}, 5)
    (took,) = s["window"]["revisit_seconds"]
    assert 60 <= took < 70
    assert max(clock.sleeps) >= 50


def test_window_full_only_revisits(tmp_path):
    rs = rows_of(2)  # 6 rows
    plan = {rs[0].url: [503], rs[1].url: [503]}
    s, http, _ = go(rs, tmp_path, plan, 2)
    # rows 0 and 1 are parked; with the window full no third row is asked before a revisit
    assert http.calls[:2] == [rs[0].url, rs[1].url]
    assert http.calls[2] in (rs[0].url, rs[1].url)
    assert s["fetched"] == 6


def test_global_pacing_one_second_and_retry_after_pauses_everything(tmp_path):
    rs = rows_of(1)
    times = []
    clock = Clock()
    http = FakeHttp({rs[0].url: [503]}, retry_after="7")
    orig = http.open_url

    def stamp(url, headers=None, **kw):
        times.append(clock.now())
        return orig(url, headers, **kw)

    http.open_url = stamp
    fetch_perimage(
        SRC, rs, tmp_path, 10**9, http_module=http, sleep=clock.sleep, clock=clock.now,
        recall_window=5,
    )  # fmt: skip
    assert all(b - a >= 0.99 for a, b in pairwise(times))
    assert times[1] - times[0] >= 7.0  # Retry-After 7 s held back the next request too


def test_no_exponential_growth_while_retry_after_is_short(tmp_path):
    rs = rows_of(1)[:1]
    s, _, clock = go(rs, tmp_path, {rs[0].url: [503] * 4}, 5, retry_after="3")
    assert s["fetched"] == 1
    assert max(clock.sleeps) <= 61  # never grows past the 60 s revisit floor


def test_row_still_503_after_30_minutes_is_unavailable_and_resumable(tmp_path):
    rs = rows_of(1)
    s, _, _ = go(rs, tmp_path, {rs[0].url: [503] * 999}, 5)
    assert s["fetched"] == 2 and s["pangaea_unavailable"] == 1 and s["window"]["unavailable"] == 1
    log = StatusLog(tmp_path, f"{SRC}-perimage")
    assert log.rows[rs[0].key]["excluded_reason"] == UNAVAILABLE_REASON
    assert not log.done(rs[0], tmp_path)  # retryable later
    s2, _, _ = go(rs, tmp_path, {}, 5)
    assert s2["fetched"] == 3


def test_deadline_stops_the_window_and_marks_rows_resumable(tmp_path):
    rs = rows_of(2)
    n = {"i": 0}

    def deadline():
        n["i"] += 1
        return n["i"] > 3

    s, _, _ = go(rs, tmp_path, {}, 5, deadline=deadline)
    assert s["fetched"] == 3 and s["pangaea_deadline"] == 3


def test_default_revisit_is_600_seconds_and_a_full_window_waits_without_requests(tmp_path):
    rs = rows_of(2)  # 6 rows
    s, http, clock = go(rs, tmp_path, {rs[0].url: [503], rs[1].url: [503]}, 2, revisit_after=600.0)
    assert s["fetched"] == 6
    assert all(took >= 600 for took in s["window"]["revisit_seconds"])
    assert sum(clock.sleeps) >= 590  # waited in 60 s chunks, no request meanwhile
    assert http.calls.count(rs[0].url) == 2


def test_revisit_never_earlier_than_retry_after(tmp_path):
    rs = rows_of(1)
    s, _, _ = go(rs, tmp_path, {rs[0].url: [503]}, 5, retry_after="30", revisit_after=5.0)
    (took,) = s["window"]["revisit_seconds"]
    assert took >= 30

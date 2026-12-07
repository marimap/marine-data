"""r17: paced per-image PANGAEA fetch (mocked http, no network)."""

from __future__ import annotations

import io
import json
import urllib.error
from email.message import Message
from typing import ClassVar

import pytest

from marinedata.pool_fetch import DEADLINE_REASON, NO_ZIP_REASON, FetchRow, StatusLog, merge_status
from marinedata.pool_fetch_perimage import PidDeadline, fetch_perimage, perimage_rows

SRC = "pangaea-roelfsema-pool"


class Resp(io.BytesIO):
    headers: ClassVar[dict[str, str]] = {"Content-Length": "0"}


class FakeHttp:
    """``plan`` maps url -> list of outcomes consumed in order (bytes or an HTTP status int)."""

    def __init__(self, plan, default=b"img", retry_after="2"):
        self.plan, self.default, self.calls = plan, default, []
        self.retry_after, self.kws = retry_after, []

    def open_url(self, url, headers=None, **kw):
        self.calls.append(url)
        self.kws.append(kw)
        seq = self.plan.get(url)
        item = seq.pop(0) if seq else self.default
        if isinstance(item, int):
            h = Message()
            if self.retry_after is not None:
                h["Retry-After"] = self.retry_after
            raise urllib.error.HTTPError(url, item, "x", h, None)
        return Resp(item)


class Clock:
    def __init__(self):
        self.t, self.sleeps = 1000.0, []

    def now(self):
        return self.t

    def sleep(self, s):
        self.sleeps.append(s)
        self.t += s


def sel(n_per=3, datasets=("877551", "877552", "877553")):
    return [
        FetchRow(
            SRC,
            f"{d}/i{i}.jpg",
            f"https://download.pangaea.de/dataset/{d}/allfiles.zip",
            f"i{i}.jpg",
            "zip_stream",
        )
        for d in datasets
        for i in range(n_per)
    ]


def urls_for(rows):
    return {r.item_id: f"https://hs.pangaea.de/Images/{r.item_id}" for r in rows}


def run(rows, tmp_path, plan=None, clock=None, retry_after="2", **kw):
    clock = clock or Clock()
    http = FakeHttp(plan or {}, retry_after=retry_after)
    s = fetch_perimage(
        SRC, rows, tmp_path, 10**9, http_module=http, sleep=clock.sleep, clock=clock.now, **kw
    )
    return s, http, clock


def test_round_robin_is_seeded_and_covers_every_dataset_early():
    rs = sel(4)
    a = perimage_rows(rs, urls_for(rs), ["877551", "877552", "877553"], seed=7)
    b = perimage_rows(rs, urls_for(rs), ["877553", "877552", "877551"], seed=7)
    c = perimage_rows(rs, urls_for(rs), ["877551", "877552", "877553"], seed=8)
    assert [r.item_id for r in a] == [r.item_id for r in b]
    assert [r.item_id for r in a] != [r.item_id for r in c]
    assert {r.item_id.split("/")[0] for r in a[:3]} == {"877551", "877552", "877553"}
    assert all(r.kind == "file" and r.url.startswith("https://hs.pangaea.de/") for r in a)


def test_row_without_image_url_raises():
    rs = sel(1)
    with pytest.raises(ValueError, match="no image url"):
        perimage_rows(rs, {}, ["877551"])


def test_requests_are_at_least_one_second_apart(tmp_path):
    rs = perimage_rows(sel(2), urls_for(sel(2)), ["877551", "877552", "877553"])
    s, http, clock = run(rs, tmp_path)
    assert s["fetched"] == 6 and len(http.calls) == 6
    assert len(clock.sleeps) == 5 and all(x >= 0.99 for x in clock.sleeps)


def test_503_backs_off_with_retry_after_then_succeeds(tmp_path):
    rs = perimage_rows(sel(1), urls_for(sel(1)), ["877551"])
    plan = {rs[0].url: [503, 503]}
    s, http, clock = run(rs, tmp_path, plan)
    assert s["fetched"] == 1 and len(http.calls) == 3
    big = [x for x in clock.sleeps if x > 1.5]
    assert big == [2.0, 2.0] or sum(big) >= 4  # Retry-After honoured, never shorter


def test_retry_after_is_waited_exactly_without_growth(tmp_path):
    rs = perimage_rows(sel(1), urls_for(sel(1)), ["877551"])
    s, http, clock = run(rs, tmp_path, {rs[0].url: [503] * 5}, retry_after="2")
    assert s["fetched"] == 1 and len(http.calls) == 6
    assert [x for x in clock.sleeps if x > 1.5] == [2.0] * 5  # no exponential growth
    assert all(kw.get("slow_retries") == 1 for kw in http.kws)  # open_url does not retry itself


def test_retry_after_zero_or_one_never_below_one_second(tmp_path):
    from marinedata.pool_fetch_perimage import backoff

    for v in ("0", "1"):
        h = Message()
        h["Retry-After"] = v
        assert backoff(0, urllib.error.HTTPError("u", 503, "x", h, None)) == 1.0


def test_retry_after_above_60_falls_back_to_capped_exponential(tmp_path):
    from marinedata.pool_fetch_perimage import backoff

    h = Message()
    h["Retry-After"] = "120"
    assert backoff(0, urllib.error.HTTPError("u", 503, "x", h, None)) == 120.0
    h2 = Message()
    h2["Retry-After"] = "9999"
    assert backoff(0, urllib.error.HTTPError("u", 503, "x", h2, None)) == 600.0


def test_no_pause_while_a_success_is_recent(tmp_path):
    ds = ("877551", "877552", "877553", "877554")
    rs = perimage_rows(sel(1, ds), urls_for(sel(1, ds)), ds)
    plan = {r.url: [503] * 7 for r in rs}  # 24 throttles in a row, but only ~50 s without success
    s, _http, clock = run(rs, tmp_path, plan)
    assert sum(clock.sleeps) < 1800 and s["failed"] == 4


def test_20_consecutive_503_and_no_success_for_60_min_pause_30_minutes(tmp_path):
    ds = tuple(f"8775{n}" for n in range(51, 67))
    rs = perimage_rows(sel(1, ds), urls_for(sel(1, ds)), ds)
    plan = {r.url: [503] * 7 for r in rs}
    s, _http, clock = run(rs, tmp_path, plan, retry_after="60")  # 6 x 60 s per row
    assert clock.sleeps.count(60.0) > 16 * 5  # the pause is slept in 60 s chunks
    assert sum(clock.sleeps) >= 3600 + 1800
    assert s["failed"] == 16


def test_backoff_is_capped_at_ten_minutes(tmp_path):
    from marinedata.pool_fetch_perimage import backoff

    exc = urllib.error.HTTPError("u", 503, "x", Message(), None)
    assert backoff(0, exc) == 10.0 and backoff(3, exc) == 80.0 and backoff(20, exc) == 600.0


def test_deadline_stops_cleanly_and_marks_rows_resumable(tmp_path):
    rs = perimage_rows(sel(2), urls_for(sel(2)), ["877551", "877552", "877553"])
    n = {"i": 0}

    def deadline():
        n["i"] += 1
        return n["i"] > 3  # three rows fetched, then the deadline

    s, http, _ = run(rs, tmp_path, deadline=deadline)
    assert s["fetched"] == 3 and s["pangaea_deadline"] == 3 and len(http.calls) == 3
    log = StatusLog(tmp_path, f"{SRC}-perimage")
    assert sum(r["excluded_reason"] == DEADLINE_REASON for r in log.rows.values()) == 3
    s2, http2, _ = run(rs, tmp_path)  # a later run resumes the 3 deadline rows only
    assert s2["fetched"] == 6 and len(http2.calls) == 3


def test_pid_deadline_is_others_exited_plus_grace(tmp_path):
    pids = tmp_path / "PIDS"
    pids.write_text("11 huggingface.co a.log\n12 download.pangaea.de b.log\n13 zenodo.org c.log\n")
    live = {11, 12, 13}
    t = {"now": 5000.0}
    d = PidDeadline(
        pids, tmp_path / "dl.json", 6 * 3600, clock=lambda: t["now"], alive=lambda p: p in live
    )
    assert d() is False
    live.discard(11)
    live.discard(13)  # 12 is our own host: ignored
    assert (
        d() is False and json.loads((tmp_path / "dl.json").read_text())["all_exited_at"] == 5000.0
    )
    t["now"] = 5000.0 + 6 * 3600 - 1
    assert d() is False
    t["now"] = 5000.0 + 6 * 3600
    assert d() is True
    live.add(11)  # persisted: a live pid later does not reopen the window
    assert d() is True


def test_missing_pids_file_is_never_a_deadline(tmp_path):
    d = PidDeadline(tmp_path / "none", tmp_path / "dl.json", 0.0, alive=lambda p: False)
    assert d() is False


def test_fetched_supersedes_pangaea_no_allfiles_zip_in_merge(tmp_path):
    rs = perimage_rows(sel(1), urls_for(sel(1)), ["877551"])
    old = StatusLog(tmp_path, SRC)
    old.add(sel(1)[0], "excluded", reason=NO_ZIP_REASON)
    run(rs, tmp_path)
    assert merge_status(tmp_path) == 1
    import pyarrow.parquet as pq

    row = pq.read_table(tmp_path / "fetch-status.parquet").to_pylist()[0]
    assert row["status"] == "fetched" and row["excluded_reason"] == ""
    # and the zip route's own log is untouched
    assert StatusLog(tmp_path, SRC).rows[sel(1)[0].key]["excluded_reason"] == NO_ZIP_REASON

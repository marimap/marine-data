"""r21: post-build PANGAEA trickle helpers (mocked, no network)."""

from __future__ import annotations

import argparse

from marinedata.cli_pool_perimage import add_perimage_subparser
from marinedata.pool_fetch import DEADLINE_REASON, UNAVAILABLE_REASON, StatusLog
from marinedata.pool_fetch_perimage import perimage_rows
from marinedata.pool_perimage_trickle import StopFile, any_of, progress, rows_not_done_by_build
from tests.test_pool_perimage import SRC, run, sel, urls_for

DS = ["877551", "877552", "877553"]


def _rows():
    rs = sel(2)
    return perimage_rows(rs, urls_for(rs), DS)


def test_selection_is_what_the_build_did_not_fetch(tmp_path):
    rows = _rows()
    build = tmp_path / "build"
    s, _, _ = run(rows[:2], build)  # the build fetched two rows
    assert s["fetched"] == 2
    log = StatusLog(build, f"{SRC}-perimage")
    log.add(rows[2], "excluded", reason=DEADLINE_REASON)
    log.add(rows[3], "excluded", reason=UNAVAILABLE_REASON)  # rows 4, 5 never attempted
    left = rows_not_done_by_build(rows, build, SRC)
    assert [r.key for r in left] == [r.key for r in rows[2:]]


def test_stop_file_stops_cleanly_and_the_rerun_resumes(tmp_path):
    rows = _rows()
    stop = tmp_path / "STOP"
    t = tmp_path / "T"
    n = {"i": 0}

    def deadline():
        n["i"] += 1
        if n["i"] > 2:
            stop.touch()
        return any_of(StopFile(stop))()

    s, http, _ = run(rows, t, deadline=deadline)
    assert s["fetched"] == 2 and s["pangaea_deadline"] == 4 and len(http.calls) == 2
    p = progress(rows, t, SRC, 10**9)
    assert (p["fetched"], p["remaining"], p["total"]) == (2, 4, 6)
    stop.unlink()
    s2, http2, _ = run(rows, t, deadline=StopFile(stop))
    assert s2["fetched"] == 6 and len(http2.calls) == 4
    assert progress(rows, t, SRC, 10**9)["remaining"] == 0


def test_progress_reports_wire_cap_and_last_error(tmp_path):
    rows = _rows()
    log = StatusLog(tmp_path, f"{SRC}-perimage")
    log.add(rows[0], "fetch_failed", reason="throttled_6x: HTTP Error 503")
    log.save_ledger(1234)
    p = progress(rows, tmp_path, SRC, 5000)
    assert p["wire_bytes"] == 1234 and p["cap"] == 5000 and p["fetched"] == 0
    assert "throttled_6x" in p["last_error"] and rows[0].item_id in p["last_error"]


def test_cli_flags_exist():
    ap = argparse.ArgumentParser()
    add_perimage_subparser(ap.add_subparsers(), lambda s: int(s))
    a = ap.parse_args(
        [
            "fetch-perimage",
            "--selection",
            "s",
            "--out",
            "o",
            "--max-bytes",
            "5",
            "--build-dir",
            "b",
            "--stop-file",
            "STOP",
            "--no-pid-deadline",
            "--status-only",
        ]
    )
    assert (a.build_dir, a.stop_file, a.no_pid_deadline, a.status_only) == ("b", "STOP", True, True)


def test_502_and_504_are_throttles_not_failed_units(tmp_path):
    import urllib.error

    from marinedata.pool_fetch_guard import is_throttle

    for code in (429, 502, 503, 504):
        assert is_throttle(urllib.error.HTTPError("u", code, "x", None, None))
        assert is_throttle(RuntimeError(f"failed after 1 attempts: HTTP Error {code}: x"))
    assert not is_throttle(urllib.error.HTTPError("u", 404, "x", None, None))
    rows = _rows()
    plan = {rows[0].url: [502, 502]}
    s, http, _ = run(rows[:1], tmp_path, plan)
    assert s["fetched"] == 1 and len(http.calls) == 3

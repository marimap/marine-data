"""r15: PANGAEA 404 skips the dataset, zero-fetch guard, post-fetch caps."""

from __future__ import annotations

from marinedata.gates.pool_config import PoolConfig
from marinedata.pool_assemble import apply_post_fetch_caps
from marinedata.pool_fetch import fetch_source
from marinedata.pool_zero_guard import zero_fetch_verdict
from tests.test_pool_fetch_zipstream import make_site as make_site
from tests.test_pool_fetch_zipstream import rows as stream_rows
from tests.test_pool_fetch_zipstream import status, zip_bytes

NOSLEEP = {"sleep": lambda _: None}


def test_404_archive_is_excluded_and_the_next_dataset_is_fetched(make_site, tmp_path):
    z = zip_bytes({"b.jpg": b"b" * 300}, descriptor=True)
    site = make_site({"/2/allfiles.zip": z})  # /1/ does not exist (404)
    rs = stream_rows(site, "/1/allfiles.zip", ["a.jpg", "c.jpg"]) + stream_rows(
        site, "/2/allfiles.zip", ["b.jpg"]
    )
    s = fetch_source("pangaea-x", rs, tmp_path, 10**7, stream_max_missing=0.10, **NOSLEEP)
    st = status(tmp_path)
    assert s["fetched"] == 1 and s["excluded"] == 2 and s["failed"] == 0
    assert st["/1/allfiles.zip:a.jpg"]["excluded_reason"] == "pangaea_no_allfiles_zip"
    assert st["/2/allfiles.zip:b.jpg"]["status"] == "fetched"


def test_stop_rule_ignores_a_404_dataset_and_judges_the_first_read_zip(make_site, tmp_path):
    za = zip_bytes({"a.jpg": b"a" * 300}, descriptor=True)
    zb = zip_bytes({"b.jpg": b"b" * 300}, descriptor=True)
    site = make_site({"/2/allfiles.zip": za, "/3/allfiles.zip": zb})
    rs = (
        stream_rows(site, "/1/allfiles.zip", ["x.jpg"])
        + stream_rows(site, "/2/allfiles.zip", ["a.jpg"] + [f"m{i}.jpg" for i in range(3)])
        + stream_rows(site, "/3/allfiles.zip", ["b.jpg"])
    )
    s = fetch_source("pangaea-x", rs, tmp_path, 10**7, stream_max_missing=0.10, **NOSLEEP)
    # the 404 dataset did not trip or consume the rule: /2/ (read, 3/4 missing) stops the source
    assert s["excluded"] == 1 and s["not_in_zip"] == 3 and s["failed"] == 1


def test_recorded_404_dataset_is_not_requested_again(make_site, tmp_path):
    site = make_site({})
    rs = stream_rows(site, "/1/allfiles.zip", ["a.jpg"])
    fetch_source("pangaea-x", rs, tmp_path, 10**7, **NOSLEEP)
    n = len(site.hits)
    s = fetch_source("pangaea-x", rs, tmp_path, 10**7, **NOSLEEP)
    assert n == 1 and len(site.hits) == 1 and s["excluded"] == 1


def test_pre_r15_404_failure_record_is_not_requested_again(make_site, tmp_path):
    site = make_site({})
    rs = stream_rows(site, "/1/allfiles.zip", ["a.jpg", "b.jpg"])
    (tmp_path / "fetch-status-pangaea-x.jsonl").write_text(
        '{"source_id": "pangaea-x", "item_id": "/1/allfiles.zip:a.jpg", "member": "a.jpg", '
        f'"url": "{site.base}/1/allfiles.zip", "status": "fetch_failed", '
        '"excluded_reason": "HTTPError: HTTP Error 404: Not Found", "image_sha256": "", '
        '"bytes": 0, "path": ""}\n'
    )
    s = fetch_source("pangaea-x", rs, tmp_path, 10**7, **NOSLEEP)
    assert site.hits == [] and s["excluded"] == 2


def _st(src, status_, reason=""):
    return {"source_id": src, "status": status_, "excluded_reason": reason}


def test_zero_fetch_guard_reports_excluded_source_but_halts_on_unrun_one():
    ex = _st("p", "excluded", "pangaea_no_allfiles_zip")
    ok = _st("s", "fetched")
    v = zero_fetch_verdict([ex, ex, ok], {"p": 2, "s": 1})
    assert v["excluded"] == {"p": {"pangaea_no_allfiles_zip": 2}} and v["halt"] == {}
    v = zero_fetch_verdict([ex, ok], {"p": 2, "s": 1, "z": 5})  # z never ran; p lost a row
    assert set(v["halt"]) == {"p", "z"}
    v = zero_fetch_verdict([_st("p", "fetch_failed", "not_processed"), ok], {"p": 1, "s": 1})
    assert "p" in v["halt"] and not v["excluded"]


def _pool(n_a, n_b, n_c, n_d):
    rows = []
    for src, reg, n in (("a", "R1", n_a), ("b", "R2", n_b), ("c", "R3", n_c), ("d", "R4", n_d)):
        rows += [
            {
                "image_sha256": f"{src}{i:04d}",
                "source_id": src,
                "region": reg,
                "excluded_reason": None,
            }
            for i in range(n)
        ]
    rows[0] = {**rows[0], "excluded_reason": "dup:1"}  # a row dedup already dropped
    return rows


def test_post_fetch_caps_trim_to_a_fixed_point_deterministically():
    rows = _pool(700, 100, 100, 100)
    cfg = PoolConfig(seed=3)
    out = apply_post_fetch_caps(rows, cfg)
    assert out == apply_post_fetch_caps(rows, cfg)
    live = [r for r in out if not r["excluded_reason"]]
    for col in ("source_id", "region"):
        top = max(sum(r[col] == v for r in live) for v in {r[col] for r in live})
        assert top <= 0.40 * len(live) + 1e-9
    assert any(r["excluded_reason"] == "cap_source" for r in out)
    assert out[0]["excluded_reason"] == "dup:1"
    assert rows[1]["excluded_reason"] is None  # input not mutated


def test_script_adopts_a_live_pool_fetch_for_its_host_and_not_a_dead_or_foreign_one(tmp_path):
    import re
    import subprocess
    from pathlib import Path

    script = (Path(__file__).parent.parent / "scripts" / "pool_build_c.sh").read_text()
    funcs = re.search(r"^host_sources\(\).*?^launch\(\)", script, re.S | re.M).group(0)
    funcs = funcs[: funcs.rindex("launch()")]
    live = subprocess.Popen(
        ["bash", "-c", "sleep 30; : marinedata pool fetch --source seatizen-sessions"]
    )
    try:
        old = (
            f"{live.pid} zenodo.org x\n{live.pid} huggingface.co x\n999999 download.pangaea.de x\n"
        )
        code = f'OLD="$1"\n{funcs}\nfor h in zenodo.org huggingface.co download.pangaea.de; do\n'
        code += 'echo "$h=$(adopt $h)"; done'
        out = subprocess.run(
            ["bash", "-c", code, "_", old], capture_output=True, text=True, check=True
        ).stdout
    finally:
        live.kill()
        live.wait()
    assert f"zenodo.org={live.pid}" in out  # live and a fetch for that host
    assert "huggingface.co=\n" in out  # live pid, but a fetch for another source
    assert "download.pangaea.de=\n" in out  # dead pid

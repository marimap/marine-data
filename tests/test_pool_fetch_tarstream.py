"""r14: tar_stream (NCRMP shards), central-directory member lookup, PANGAEA stop rule."""

# ruff: noqa: F401, F811
from __future__ import annotations

import io
import tarfile
import zipfile

import pyarrow as pa
import pyarrow.parquet as pq

from marinedata.pool_fetch import FetchRow, fetch_source, rows_from_table
from marinedata.pool_fetch_shards import ShardState
from tests.test_pool_fetch import Site, by_item, make_site

NOSLEEP = {"sleep": lambda _: None}


def tar_of(names: list[str]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tf:
        for n in names:
            info = tarfile.TarInfo(n)
            info.size = 60
            tf.addfile(info, io.BytesIO(n.split("/")[-1].encode()[:1] * 60))
    return buf.getvalue()


def tar_rows(names: list[str]) -> list[FetchRow]:
    return [FetchRow("ncrmp", n.split("/")[-1], "", n, "tar_stream") for n in names]


def resolver(site: Site, paths: list[str]):
    return lambda source, http: [f"{site.base}{p}" for p in paths]


def test_tar_stream_keeps_selected_members_across_shards_and_resumes(make_site, tmp_path):
    site = make_site(
        {
            "/s0.tar": tar_of(["images/a.jpg", "images/skip0.jpg"]),
            "/s1.tar": tar_of(["images/skip1.jpg", "images/b.jpg"]),
            "/s2.tar": tar_of(["images/c.jpg"]),
        }
    )
    res = resolver(site, ["/s0.tar", "/s1.tar", "/s2.tar"])
    rows = tar_rows(["images/a.jpg", "images/b.jpg", "images/zzz.jpg"])
    s = fetch_source("ncrmp", rows, tmp_path, 10**6, shard_resolver=res, **NOSLEEP)
    st = by_item(tmp_path)
    assert (s["fetched"], s["not_in_shard"], s["failed"]) == (2, 1, 0)
    assert st["zzz.jpg"]["excluded_reason"] == "not_in_shard"
    assert [h[0] for h in site.hits] == ["/s0.tar", "/s1.tar", "/s2.tar"]
    assert ShardState(tmp_path, "ncrmp").done == {f"{site.base}/s{i}.tar" for i in range(3)}
    n = len(site.hits)
    fetch_source("ncrmp", rows, tmp_path, 10**6, shard_resolver=res, **NOSLEEP)  # all done
    assert len(site.hits) == n
    stored = list((tmp_path / "images" / "ncrmp").rglob("*.jpg*")) + list(
        (tmp_path / "images" / "ncrmp").rglob("*.part")
    )
    assert len(stored) == 2  # only the two selected members, nothing else written


def test_tar_stream_stops_reading_shards_once_everything_is_in(make_site, tmp_path):
    site = make_site({"/s0.tar": tar_of(["images/a.jpg"]), "/s1.tar": tar_of(["images/b.jpg"])})
    s = fetch_source(
        "ncrmp",
        tar_rows(["images/a.jpg"]),
        tmp_path,
        10**6,
        shard_resolver=resolver(site, ["/s0.tar", "/s1.tar"]),
        **NOSLEEP,
    )
    assert s["fetched"] == 1 and [h[0] for h in site.hits] == ["/s0.tar"]


def test_tar_stream_failed_shard_makes_leftovers_failed_not_not_in_shard(make_site, tmp_path):
    site = make_site({"/s1.tar": tar_of(["images/b.jpg"])})  # /s0.tar -> 404
    s = fetch_source(
        "ncrmp",
        tar_rows(["images/a.jpg", "images/b.jpg"]),
        tmp_path,
        10**6,
        shard_resolver=resolver(site, ["/s0.tar", "/s1.tar"]),
        **NOSLEEP,
    )
    st = by_item(tmp_path)
    assert (s["fetched"], s["failed"], s["not_in_shard"]) == (1, 1, 0)
    assert st["a.jpg"]["excluded_reason"].startswith("shard_error: s0.tar")
    assert ShardState(tmp_path, "ncrmp").done == {f"{site.base}/s1.tar"}  # s0 is retried next run


def test_tar_member_without_url_is_read_as_tar_stream(tmp_path):
    path = tmp_path / "f.parquet"
    t = pa.table(
        {
            k: [v]
            for k, v in zip(
                ("source_id", "item_id", "url", "member", "kind"),
                ("n", "a", "", "images/a.jpg", "tar_member"),
                strict=True,
            )
        }
    )
    pq.write_table(t, path)
    assert rows_from_table(path)[0].kind == "tar_stream"


def zip_of(members: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as zf:
        for n, d in members.items():
            zf.writestr(n, d)
    return buf.getvalue()


def test_zip_member_resolved_by_basename_from_central_directory(make_site, tmp_path):
    z = zip_of(
        {
            "DCIM/2015/a.JPG": b"a" * 80,
            "DCIM/2016/dup.JPG": b"d" * 80,
            "DCIM/2017/dup.JPG": b"e" * 80,
            "DCIM/exact.JPG": b"x" * 80,
        }
    )
    site = make_site({"/z.zip": z})
    rows = [
        FetchRow("seatizen", m, f"{site.base}/z.zip", m, "zip_member")
        for m in ("a.JPG", "DCIM/exact.JPG", "dup.JPG", "gone.JPG")
    ]
    s = fetch_source("seatizen", rows, tmp_path, 10**6, **NOSLEEP)
    st = by_item(tmp_path)
    assert (s["fetched"], s["not_in_zip"], s["failed"]) == (2, 1, 1)
    assert st["gone.JPG"]["status"] == "not_in_zip"
    assert st["dup.JPG"]["excluded_reason"].startswith("ambiguous_member_in_zip")


def test_hf_shard_urls_filters_by_include_and_sorts():
    import json

    from marinedata.pool_fetch_shards import hf_shard_urls

    tree = [
        {"type": "file", "path": "train-images-01.tar"},
        {"type": "file", "path": "points.csv"},
        {"type": "file", "path": "train-images-00.tar"},
        {"type": "directory", "path": "train-images-99.tar"},
    ]

    class Http:
        def open_url(self, url):
            assert url == "https://huggingface.co/api/datasets/o/r/tree/main"
            return io.BytesIO(json.dumps(tree).encode())

    assert hf_shard_urls("o/r", "main", ["train-images-*.tar"], Http()) == [
        "https://huggingface.co/datasets/o/r/resolve/main/train-images-00.tar",
        "https://huggingface.co/datasets/o/r/resolve/main/train-images-01.tar",
    ]

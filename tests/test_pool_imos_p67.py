from __future__ import annotations

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from marinedata.harvest.api_route import route_from_harvest
from marinedata.pool_imos_p67 import (
    aligned_embeddings,
    embed_retained,
    merge_privacy,
    updated_context,
)

HOST = "imos.example.org"
BLOCK = {
    "route": "documented-api",
    "api_hosts": [HOST],
    "evidence_url": "https://x/doc",
    "rate_limit_rps": 4,
}


def test_host_override_raises_ceiling_for_that_host_only() -> None:
    over = {HOST: {"max_rps": 4.0, "note": "approved"}}
    assert route_from_harvest(BLOCK, 1.0, over).covers(HOST)
    with pytest.raises(ValueError, match="at most 1"):
        route_from_harvest(BLOCK, 1.0, None)
    with pytest.raises(ValueError, match="at most 1"):
        route_from_harvest({**BLOCK, "api_hosts": [HOST, "other.org"]}, 1.0, over)
    with pytest.raises(ValueError, match="at most 4"):
        route_from_harvest({**BLOCK, "rate_limit_rps": 5}, 1.0, over)


def test_registry_override_validates_imos_spec() -> None:
    from marinedata.harvest.config import load_config, validate_spec_block
    from marinedata.ingest_source import IngestSpec

    spec = IngestSpec.load(__import__("pathlib").Path("registry/ingest-specs/imos-auv-pool.yaml"))
    assert validate_spec_block(spec.harvest) == []
    assert load_config().api_route_max_rps == 1.0


def _priv(shas: list[str]) -> pa.Table:
    return pa.table({"image_sha256": shas, "face_identifiable": [False] * len(shas)})


def test_merge_privacy_dedups_by_sha(tmp_path) -> None:
    pq.write_table(_priv(["a", "b"]), tmp_path / "b.parquet")
    pq.write_table(_priv(["b", "c"]), tmp_path / "e.parquet")
    assert (
        merge_privacy(tmp_path / "b.parquet", tmp_path / "e.parquet", tmp_path / "o.parquet") == 3
    )


def test_embed_resume_and_alignment(tmp_path) -> None:
    rows = [
        {"source_id": "p", "image_sha256": "s0", "image_path": "0", "excluded_reason": ""},
        {"source_id": "i", "image_sha256": "s1", "image_path": "1", "excluded_reason": ""},
        {"source_id": "i", "image_sha256": "s2", "image_path": "2", "excluded_reason": "dup:x"},
        {"source_id": "i", "image_sha256": "s3", "image_path": "3", "excluded_reason": None},
    ]
    calls: list[int] = []

    def fn(paths):
        calls.append(len(paths))
        return np.array([[float(p.name)] * 2 for p in paths], np.float32)

    shas, vecs = embed_retained(rows, "i", tmp_path, fn, tmp_path / "ck", chunk=1)
    assert shas == ["s1", "s3"] and calls == [1, 1]
    embed_retained(rows, "i", tmp_path, fn, tmp_path / "ck", chunk=1)
    assert calls == [1, 1]  # resumed from checkpoints
    out = aligned_embeddings(rows, np.ones((1, 2), np.float32), shas, vecs)
    assert out.tolist() == [[1, 1], [1, 1], [0, 0], [3, 3]]
    ctx = updated_context({"dedup_run": {"decon": True}, "audits": 1}, rows, 9, "n")
    assert ctx["audits"] == 1 and ctx["dedup_run"]["inputs_digest"] == ctx["inputs_digest"]

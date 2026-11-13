"""r7: sweet-corals pool rows use item_id = member path end to end."""

from __future__ import annotations

import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from marinedata.pool_fetch import merge_status, rekey_item_ids_to_member, rows_from_table

M = ["siteA/raw/GP001.JPG", "siteB/raw/GP001.JPG"]


def _log(out: Path, ids: list[str]) -> None:
    recs = [
        {"source_id": "s", "item_id": i, "member": m, "url": "u", "status": "fetched",
         "excluded_reason": "", "image_sha256": "x", "bytes": 1, "path": "p"}
        for i, m in zip(ids, M, strict=True)
    ]  # fmt: skip
    (out / "fetch-status-s.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))


def test_rekey_sets_item_id_to_member_and_is_idempotent(tmp_path: Path) -> None:
    _log(tmp_path, ["GP001.JPG", "GP001.JPG"])
    assert rekey_item_ids_to_member(tmp_path, "s") == 2
    assert rekey_item_ids_to_member(tmp_path, "s") == 0
    merge_status(tmp_path)
    assert pq.read_table(tmp_path / "fetch-status.parquet")["item_id"].to_pylist() == M


def test_rekey_refuses_non_unique_members(tmp_path: Path) -> None:
    _log(tmp_path, ["a", "b"])
    p = tmp_path / "fetch-status-s.jsonl"
    p.write_text(p.read_text().replace(M[1], M[0]))
    with pytest.raises(ValueError, match="not unique"):
        rekey_item_ids_to_member(tmp_path, "s")


def test_rows_from_table_rejects_duplicate_item_ids(tmp_path: Path) -> None:
    cols = {"source_id": ["s", "s"], "item_id": ["GP001.JPG"] * 2, "url": ["u", "u"],
            "member": M, "kind": ["file", "file"]}  # fmt: skip
    pq.write_table(pa.table(cols), tmp_path / "sel.parquet")
    with pytest.raises(ValueError, match="duplicate item_id"):
        rows_from_table(tmp_path / "sel.parquet")

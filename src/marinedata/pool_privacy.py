"""The privacy stage of ``pool assemble``: ``privacy-scan`` over the live pool images, then
``privacy_flag`` / ``excluded_reason`` per row. Rows are never dropped; a row the scan could not
decode stays unscanned, so the gate's P6 coverage count honestly falls short.

Flags (face score bands from :mod:`marinedata.privacy.policy`, the release policy):
* ``face_identifiable`` -- an identifiable face or a score >= the exclude band -> ``privacy_face``.
* ``possible_face`` -- score in the flag band; kept (the release policy keeps these).
* ``person_present`` -- a body but no face flag; kept unless ``exclude_person``
  (then ``privacy_person``).
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .privacy.policy import EXCLUDE, FLAG, POSSIBLE_FACE, band, max_face_score

FACE_IDENTIFIABLE = "face_identifiable"
PERSON_PRESENT = "person_present"
SHARD_ROWS = 256


def write_scan_shards(
    rows: Sequence[Mapping[str, Any]], pool_dir: Path, out_dir: Path
) -> list[Path]:
    """Live rows as ``images/*.parquet``-style shards (sha256 + image bytes) for the scanner."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    out_dir.mkdir(parents=True, exist_ok=True)
    live = sorted(
        (r for r in rows if r["status"] == "fetched" and not r["excluded_reason"]),
        key=lambda r: r["image_sha256"],
    )
    paths = []
    for n, lo in enumerate(range(0, len(live), SHARD_ROWS)):
        part = live[lo : lo + SHARD_ROWS]
        table = pa.table(
            {
                "image_sha256": [r["image_sha256"] for r in part],
                "image": [{"bytes": (pool_dir / r["image_path"]).read_bytes()} for r in part],
            }
        )
        path = out_dir / f"part-{n:05d}.parquet"
        pq.write_table(table, path)
        paths.append(path)
    return paths


def classify(rec: Mapping[str, Any]) -> str | None:
    """The ``privacy_flag`` for one scan record, or ``None``."""
    score = max_face_score(rec.get("face_boxes"))
    if rec.get("face_identifiable") or band(score) == EXCLUDE:
        return FACE_IDENTIFIABLE
    if band(score) == FLAG:
        return POSSIBLE_FACE
    return PERSON_PRESENT if rec.get("person_boxes") else None


def apply_privacy(
    rows: Sequence[dict[str, Any]], records: Mapping[str, Mapping[str, Any]], exclude_person: bool
) -> tuple[list[dict[str, Any]], int]:
    """New rows with ``privacy_flag`` (+ ``excluded_reason`` ``privacy_face``/``privacy_person`` on
    a row not already excluded) and the number of retained-eligible rows the scan covered."""
    out, scanned = [], 0
    for r in rows:
        r = dict(r)
        rec = records.get(r["image_sha256"])
        if rec is not None and r["status"] == "fetched":
            flag = classify(rec)
            r["privacy_flag"] = flag
            if not r["excluded_reason"]:
                scanned += 1
                if flag == FACE_IDENTIFIABLE:
                    r["excluded_reason"] = "privacy_face"
                elif flag == PERSON_PRESENT and exclude_person:
                    r["excluded_reason"] = "privacy_person"
        out.append(r)
    return out, scanned


def privacy_per_source(
    rows: Sequence[Mapping[str, Any]], records: Mapping[str, Mapping[str, Any]]
) -> dict[str, dict[str, int]]:
    """``source_id -> counts`` over the scanned rows: scanned, any face box, face_identifiable,
    possible_face, any person box (so divers in frame are visible per source)."""
    table: dict[str, Counter] = {}
    for r in rows:
        rec = records.get(r["image_sha256"])
        if rec is None or r["status"] != "fetched":
            continue
        c = table.setdefault(r["source_id"], Counter())
        c["scanned"] += 1
        c["any_face_box"] += bool(rec.get("face_boxes"))
        c["person_boxes"] += bool(rec.get("person_boxes"))
        c[str(r.get("privacy_flag") or "clear")] += 1
    return {s: dict(sorted(c.items())) for s, c in sorted(table.items())}


def run_privacy_stage(
    rows: Sequence[dict[str, Any]],
    pool_dir: Path,
    face_weights: Path,
    person_weights: Path | None,
    exclude_person: bool,
    scan_fn=None,  # type: ignore[no-untyped-def]
) -> tuple[list[dict[str, Any]], int, dict[str, Any]]:
    """Scan the live rows; return new rows, the covered count and the scan stats."""
    import shutil
    import tempfile

    import pyarrow.parquet as pq

    from .privacy.scan import scan

    out_path = pool_dir / "privacy.parquet"
    tmp = Path(tempfile.mkdtemp(prefix="pool-privacy-", dir=pool_dir))
    try:
        shards = write_scan_shards(rows, pool_dir, tmp)
        stats = (scan_fn or scan)(
            parquet_paths=shards,
            output_path=out_path,
            face_weights=face_weights,
            person_weights=person_weights,
        )
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    recs = (
        {r["image_sha256"]: r for r in pq.read_table(out_path).to_pylist()}
        if out_path.is_file()
        else {}
    )
    new_rows, scanned = apply_privacy(rows, recs, exclude_person)
    summary = {
        "decode_errors": getattr(stats, "decode_errors", 0),
        "per_source": privacy_per_source(new_rows, recs),
    }
    return new_rows, scanned, summary

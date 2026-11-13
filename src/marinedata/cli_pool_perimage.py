"""``marinedata pool fetch-perimage`` (r17): paced per-image fetch of PANGAEA datasets that
have no ``allfiles.zip``. Datasets are read from the zip route's own status log (rows recorded
as ``pangaea_no_allfiles_zip`` / 404), image urls from the metadata table."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def run_perimage(args: argparse.Namespace) -> int:
    import pyarrow.parquet as pq

    from .cli_pool import make_installer
    from .pool_fetch import StatusLog, merge_status, rows_from_table
    from .pool_fetch_guard import HostLocked
    from .pool_fetch_perimage import PidDeadline, fetch_perimage, perimage_rows
    from .pool_fetch_resize import ResizeSpec

    out = Path(args.out)
    sel = rows_from_table(Path(args.selection), [args.source])
    zip_log = StatusLog(out, args.source)
    datasets = sorted(
        {
            r.item_id.split("/", 1)[0]
            for r in sel
            if r.kind == "zip_stream" and zip_log.known_missing_zip(r.url)
        }
    )
    meta = Path(args.metadata or out / "metadata-r3" / f"metadata-{args.source}.parquet")
    urls = {
        str(r["id"]): str(r["url"]) for r in pq.read_table(meta, columns=["id", "url"]).to_pylist()
    }
    rows = perimage_rows(sel, urls, datasets, args.seed)
    if not rows:
        print("no per-image rows (no dataset is recorded as lacking an allfiles.zip)")
        return 2
    deadline = PidDeadline(
        Path(args.pids_file or out / "PIDS"),
        out / "pangaea-perimage-deadline.json",
        args.deadline_grace_hours * 3600,
    )
    resize = ResizeSpec(args.max_side, args.jpeg_quality) if args.max_side else None
    try:
        s = fetch_perimage(
            args.source,
            rows,
            out,
            args.max_bytes,
            installer=make_installer(Path(args.specs), out),
            resize=resize,
            min_free_bytes=int(args.min_free_gb * 1e9),
            deadline=deadline,
            recall_window=args.recall_window,
            revisit_after=args.revisit_after,
        )
    except HostLocked as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 3
    merge_status(out)
    print(json.dumps({**s, "datasets": len(datasets)}, sort_keys=True))
    return (
        0 if s["failed"] == s["cap_reached"] == s["disk_low"] == s["pangaea_deadline"] == 0 else 1
    )


def add_perimage_subparser(psub: argparse._SubParsersAction, parse_bytes) -> None:  # type: ignore[no-untyped-def]
    q = psub.add_parser(
        "fetch-perimage",
        help="Paced one-by-one fetch of PANGAEA datasets without an allfiles.zip (r17)",
    )
    q.add_argument("--selection", required=True)
    q.add_argument("--out", required=True)
    q.add_argument("--source", default="pangaea-roelfsema-pool")
    q.add_argument("--metadata", default=None, help="metadata parquet (id, url); default r3 table")
    q.add_argument("--max-bytes", required=True, type=parse_bytes)
    q.add_argument("--max-side", type=int, default=None)
    q.add_argument("--jpeg-quality", type=int, default=90)
    q.add_argument("--min-free-gb", type=float, default=30.0)
    q.add_argument("--seed", type=int, default=0, help="seed of the round-robin order")
    q.add_argument("--pids-file", default=None, help="OUT/PIDS: the deadline watches these fetches")
    q.add_argument(
        "--deadline-grace-hours",
        type=float,
        default=6.0,
        help="stop this long after every other fetch has exited (rows left: pangaea_deadline)",
    )
    q.add_argument(
        "--recall-window",
        type=int,
        default=0,
        help="rows kept waiting on a 503 while the next ones are asked for (0 = one at a time)",
    )
    q.add_argument(
        "--revisit-after",
        type=float,
        default=600.0,
        help="seconds before a 503'd row is asked for again (at least its Retry-After)",
    )
    q.add_argument("--specs", default="registry/ingest-specs")
    q.set_defaults(func=run_perimage)

"""``marinedata pool fetch-perimage`` (r17): paced per-image fetch of PANGAEA datasets that
have no ``allfiles.zip``. Datasets are read from the zip route's own status log (rows recorded
as ``pangaea_no_allfiles_zip`` / 404), image urls from the metadata table."""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path


def run_perimage(args: argparse.Namespace) -> int:
    import pyarrow.parquet as pq

    from .cli_pool import make_installer
    from .pool_fetch import StatusLog, merge_status, rows_from_table
    from .pool_fetch_guard import HostLocked
    from .pool_fetch_perimage import PidDeadline, fetch_perimage, perimage_rows
    from .pool_fetch_resize import ResizeSpec
    from .pool_perimage_trickle import (
        StopFile,
        any_of,
        build_remaining_cap,
        dumps,
        progress,
        rows_not_done_by_build,
    )

    out = Path(args.out)
    build = Path(args.build_dir) if args.build_dir else out
    sel = rows_from_table(Path(args.selection), [args.source])
    zip_log = StatusLog(build, args.source)
    datasets = sorted(
        {
            r.item_id.split("/", 1)[0]
            for r in sel
            if r.kind == "zip_stream" and zip_log.known_missing_zip(r.url)
        }
    )
    meta = Path(args.metadata or build / "metadata-r3" / f"metadata-{args.source}.parquet")
    urls = {
        str(r["id"]): str(r["url"]) for r in pq.read_table(meta, columns=["id", "url"]).to_pylist()
    }
    rows = perimage_rows(sel, urls, datasets, args.seed)
    if args.build_dir:  # trickle: only what the build did not fetch
        rows = rows_not_done_by_build(rows, build, args.source)
    cap_fn = None
    if args.total_cap_bytes and args.build_dir:  # r22: cap = total - the build's ledgers
        cap_fn = lambda: build_remaining_cap(build, args.total_cap_bytes)  # noqa: E731
    if args.status_only:
        cap = cap_fn() if cap_fn else args.max_bytes
        print(dumps(progress(rows, out, args.source, cap)))
        return 0
    if not rows:
        print("no per-image rows (no dataset is recorded as lacking an allfiles.zip)")
        return 2
    checks = []
    if not args.no_pid_deadline:
        checks.append(
            PidDeadline(
                Path(args.pids_file or out / "PIDS"),
                out / "pangaea-perimage-deadline.json",
                args.deadline_grace_hours * 3600,
            )
        )
    if args.stop_file:
        checks.append(StopFile(Path(args.stop_file)))
    deadline = any_of(*checks)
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
            cap_fn=cap_fn,
        )
    except HostLocked as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 3
    except Exception:  # r22: a crash exits >= 2, never 0/1 ("some rows failed")
        print(f"error: fetch-perimage raised:\n{traceback.format_exc()}", file=sys.stderr)
        return 4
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
    q.add_argument(
        "--build-dir",
        default=None,
        help="trickle: the build's OUT (read-only: zip log, metadata, per-image log); rows it "
        "did not fetch are taken, status and images go to --out",
    )
    q.add_argument(
        "--total-cap-bytes",
        type=parse_bytes,
        default=None,
        help="trickle: wire cap = this total minus every ledger in --build-dir, re-read hourly "
        "(--max-bytes is the value at start)",
    )
    q.add_argument("--stop-file", default=None, help="stop cleanly once this file exists")
    q.add_argument(
        "--no-pid-deadline", action="store_true", help="no 'others exited + grace' deadline"
    )
    q.add_argument(
        "--status-only", action="store_true", help="print totals/remaining as JSON; no fetch"
    )
    q.add_argument("--specs", default="registry/ingest-specs")
    q.set_defaults(func=run_perimage)

"""``marinedata curate select|run|audit``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import CurationConfigError, load_curation_config


def _cmd_select(args: argparse.Namespace) -> int:
    from .select import heldout_keys_from_coco, run_select

    cfg = load_curation_config(args.config)
    profile = cfg.profile(args.profile)
    heldout: set[str] = set()
    for p in args.heldout_coco or []:
        heldout |= heldout_keys_from_coco(p, profile)
    for p in args.heldout_keys or []:
        heldout |= {k.strip() for k in p.read_text().splitlines() if k.strip()}
    summary = run_select(
        args.meta, args.out, profile, cfg, heldout=heldout, apply_cap=not args.no_caps
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


def _cmd_select_pool(args: argparse.Namespace) -> int:
    from ..gates.pool_config import load_pool_config
    from .pool_select import run_select_pool

    cfg = load_curation_config(args.config)
    heldout: set[str] = set()
    for p in args.heldout_keys or []:
        heldout |= {k.strip() for k in p.read_text().splitlines() if k.strip()}
    summary = run_select_pool(
        args.meta,
        args.out,
        cfg,
        heldout=heldout,
        pool_cfg=load_pool_config(),
        apply_cap=not args.no_caps,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 1 if summary["cap_error"] else 0


def _cmd_run(args: argparse.Namespace) -> int:
    import pyarrow as pa
    import pyarrow.parquet as pq

    from .cascade import run_cascade

    cfg = load_curation_config(args.config)
    rows = [r for r in pq.read_table(args.selection).to_pylist() if r["selected"]]
    items = [(r["item_id"], args.images_root / r["relative_path"]) for r in rows]
    res = run_cascade(items, cfg.cascade)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(res), args.out)
    failed = sum(1 for r in res if r["cascade_reason"])
    print(f"cascade: {len(res)} items, {failed} failed -> {args.out}")
    return 0


def _cmd_audit(args: argparse.Namespace) -> int:
    from .audit import write_audit

    cfg = load_curation_config(args.config)
    n = write_audit(
        args.selection, args.out, args.n, args.seed if args.seed is not None else cfg.seed
    )
    print(f"audit sheet: {n} rows -> {args.out}")
    return 0


def _guard(fn):  # type: ignore[no-untyped-def]
    def run(args: argparse.Namespace) -> int:
        try:
            return fn(args)
        except (CurationConfigError, ValueError, KeyError) as exc:
            print(f"curate: {exc}", file=sys.stderr)
            return 1

    return run


def add_curate_subparser(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("curate", help="Pretrain-pool curation: select, cascade, audit")
    csub = p.add_subparsers(dest="curate_command", required=True)

    def common(q: argparse.ArgumentParser) -> None:
        q.add_argument(
            "--config", type=Path, help="curation.yaml (default: registry/curation.yaml)"
        )

    q = csub.add_parser("select", help="Metadata-only selection -> selection.parquet")
    common(q)
    q.add_argument("--meta", type=Path, nargs="+", required=True, help="metadata parquet/CSV")
    q.add_argument("--profile", required=True, help="profile name in curation.yaml")
    q.add_argument("--out", type=Path, required=True, help="output dir")
    q.add_argument("--heldout-coco", type=Path, action="append", help="COCO json of a held-out set")
    q.add_argument("--heldout-keys", type=Path, action="append", help="file of group keys")
    q.add_argument("--no-caps", action="store_true", help="skip apply_caps (recorded in summary)")
    q.set_defaults(func=_guard(_cmd_select))

    q = csub.add_parser(
        "select-pool", help="Cross-source pool selection over per-source metadata tables"
    )
    common(q)
    q.add_argument("--meta", type=Path, nargs="+", required=True, help="pool metadata parquet/CSV")
    q.add_argument("--out", type=Path, required=True, help="output dir")
    q.add_argument("--heldout-keys", type=Path, action="append", help="file of group keys")
    q.add_argument("--no-caps", action="store_true", help="skip apply_caps (recorded in summary)")
    q.set_defaults(func=_guard(_cmd_select_pool))

    q = csub.add_parser("run", help="Cheap cascade over fetched images of selected rows")
    common(q)
    q.add_argument("--selection", type=Path, required=True)
    q.add_argument("--images-root", type=Path, required=True)
    q.add_argument("--out", type=Path, required=True)
    q.set_defaults(func=_guard(_cmd_run))

    q = csub.add_parser("audit", help="TSV sample sheet for human review")
    common(q)
    q.add_argument("--selection", type=Path, required=True)
    q.add_argument("--out", type=Path, required=True)
    q.add_argument("-n", type=int, default=200)
    q.add_argument("--seed", type=int)
    q.set_defaults(func=_guard(_cmd_audit))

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
    from ..pool_allot import read_allotments
    from .pool_plan import load_plan
    from .pool_select import pinned_surrogates, run_select_pool

    cfg = load_curation_config(args.config)
    heldout: set[str] = set()
    for p in args.heldout_keys or []:
        heldout |= {k.strip() for k in p.read_text().splitlines() if k.strip()}
    plan = load_plan(args.plan) if args.plan else None
    summary = run_select_pool(
        args.meta,
        args.out,
        cfg,
        heldout=heldout,
        pool_cfg=load_pool_config(),
        apply_cap=not args.no_caps,
        source_max_rows=plan["source_max_rows"] if plan else None,
        excluded_sources=plan["excluded_sources"] if plan else None,
        pinned=pinned_surrogates(getattr(args, "pinned_pool", None) or []),
        allotments=read_allotments(args.allotments) if getattr(args, "allotments", None) else None,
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
    cfg = load_curation_config(args.config)
    seed = args.seed if args.seed is not None else cfg.seed
    if args.html:
        return _audit_html(args, seed)
    if args.selection is None or args.out is None:
        raise ValueError("audit needs --selection and --out (or --html with --pool-dir)")
    from .audit import write_audit

    n = write_audit(args.selection, args.out, args.n, seed)
    print(f"audit sheet: {n} rows -> {args.out}")
    return 0


def _audit_html(args: argparse.Namespace, seed: int) -> int:
    from ..gates.pool_config import load_pool_config
    from ..gates.pool_load import read_rows
    from .audit_html import write_review_pages
    from .audit_pool import load_pool_sample, source_ids

    if args.pool_dir is None or args.out_dir is None:
        raise ValueError("audit --html needs --pool-dir and --out-dir")
    pcfg = load_pool_config(args.pool_config)
    sources = args.source or source_ids(read_rows(args.pool_dir))
    for source in sources:
        sample, n_retained = load_pool_sample(args.pool_dir, source, pcfg, seed)
        if not sample:
            print(f"audit: {source}: no fetched images to review", file=sys.stderr)
            continue
        trial = n_retained < pcfg.audit_min_source_rows
        for path, size, count in write_review_pages(
            args.pool_dir, sample, source, args.out_dir, pcfg, seed, trial
        ):
            print(
                f"audit page: {path} ({count} images, {size / 1e6:.1f} MB"
                f"{', TRIAL' if trial else ''})"
            )
    return 0


def _topup_input(args: argparse.Namespace):  # type: ignore[no-untyped-def]
    """Regenerate the P5 top-up sample (``--topup-spec`` and friends) or None."""
    if not args.topup_spec:
        return None
    from ..gates.pool_load import read_rows
    from .audit_ingest import TopupInput
    from .audit_topup import (
        candidate_ids,
        image_resolver,
        new_release_ids,
        parse_spec,
        recorded_resolver,
        topup_sample,
        write_candidates,
    )

    if not (args.topup_base_sheet and args.topup_release and args.topup_shard_tag):
        raise ValueError(
            "--topup-spec needs --topup-base-sheet, --topup-release, --topup-shard-tag"
        )
    spec = parse_spec(args.topup_spec)
    rows = read_rows(args.pool_dir)
    files = image_resolver(args.pool_dir, spec.source, args.topup_image_root or [])
    cand = args.topup_candidates
    if args.topup_write_candidates:
        if cand is None:
            raise ValueError("--topup-write-candidates needs --topup-candidates <path>")
        write_candidates(cand, candidate_ids(rows, spec, files))
    elif cand is not None and not cand.is_file():
        raise ValueError(f"recorded candidate list {cand} not found")
    sample = topup_sample(
        rows,
        new_release_ids(args.topup_release, args.topup_shard_tag),
        spec,
        args.topup_seed,
        recorded_resolver(cand) if cand is not None else files,
    )
    return TopupInput(args.topup_base_sheet, args.topup_seed, spec, sample, cand)


def _cmd_audit_ingest(args: argparse.Namespace) -> int:
    from ..gates.pool_config import load_pool_config
    from .audit_ingest import AuditSheetError, ingest

    cfg = load_curation_config(args.config)
    seed = args.seed if args.seed is not None else cfg.seed
    try:
        topup = _topup_input(args)
        source, res = ingest(
            args.tsv,
            args.pool_dir,
            load_pool_config(args.pool_config),
            seed,
            dropped_reef_mode=args.dropped_reef_mode,
            topup=topup,
        )
    except (AuditSheetError, ValueError) as exc:
        print(f"curate audit-ingest: refused: {exc}", file=sys.stderr)
        return 1
    print(json.dumps({source: res}, indent=2, sort_keys=True))
    return 0 if res["verdict"] == "PASS" else 1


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
    q.add_argument(
        "--pinned-pool",
        type=Path,
        action="append",
        help="pool dir (pool.parquet) whose kept rows the caps never trim; repeatable",
    )
    q.add_argument(
        "--allotments", type=Path, help="allotments JSON (pool_allot): admit up to it, then cap"
    )
    q.set_defaults(func=_guard(_cmd_select))

    q = csub.add_parser(
        "select-pool", help="Cross-source pool selection over per-source metadata tables"
    )
    common(q)
    q.add_argument("--meta", type=Path, nargs="+", required=True, help="pool metadata parquet/CSV")
    q.add_argument("--out", type=Path, required=True, help="output dir")
    q.add_argument("--heldout-keys", type=Path, action="append", help="file of group keys")
    q.add_argument("--no-caps", action="store_true", help="skip apply_caps (recorded in summary)")
    q.add_argument(
        "--plan",
        type=Path,
        help="plan yaml (registry/pool-plans/): source_max_rows per-source row caps",
    )
    q.set_defaults(func=_guard(_cmd_select_pool))

    q = csub.add_parser("run", help="Cheap cascade over fetched images of selected rows")
    common(q)
    q.add_argument("--selection", type=Path, required=True)
    q.add_argument("--images-root", type=Path, required=True)
    q.add_argument("--out", type=Path, required=True)
    q.set_defaults(func=_guard(_cmd_run))

    q = csub.add_parser("audit", help="TSV sample sheet for human review, or --html pages")
    common(q)
    q.add_argument("--selection", type=Path, help="selection.parquet (TSV mode)")
    q.add_argument("--out", type=Path, help="TSV path (TSV mode)")
    q.add_argument("-n", type=int, default=200)
    q.add_argument("--seed", type=int)
    q.add_argument(
        "--html", action="store_true", help="blind self-contained review pages per source"
    )
    q.add_argument("--pool-dir", type=Path, help="assembled pool dir (--html)")
    q.add_argument("--out-dir", type=Path, help="directory for the pages (--html)")
    q.add_argument("--source", action="append", help="only this source (repeatable; --html)")
    q.add_argument("--pool-config", type=Path, help="pool.yaml (default: registry/pool.yaml)")
    q.set_defaults(func=_guard(_cmd_audit))

    q = csub.add_parser(
        "audit-ingest", help="Validate + score filled review sheet(s); write pool-context audits"
    )
    common(q)
    q.add_argument("tsv", type=Path, nargs="+", help="exported sheet(s) of ONE source")
    q.add_argument("--pool-dir", type=Path, required=True)
    q.add_argument("--seed", type=int)
    q.add_argument("--pool-config", type=Path, help="pool.yaml (default: registry/pool.yaml)")
    q.add_argument(
        "--dropped-reef-mode",
        choices=("gating", "informational"),
        default="gating",
        help="dropped-reef rate fails the audit (gating, default) or is only reported "
        "(informational: the plan's p5 setting)",
    )
    q.add_argument("--topup-spec", help="P5 top-up: <source>=<n_kept>:<n_dropped>[:<drop prefix>]")
    q.add_argument("--topup-seed", type=int, default=51001, help="top-up sampling seed")
    q.add_argument("--topup-base-sheet", type=Path, help="earlier audited sheet of the source")
    q.add_argument("--topup-release", type=Path, help="release dir holding the NEW shards")
    q.add_argument("--topup-shard-tag", help="tag of the new shards (train-<tag>-*)")
    q.add_argument(
        "--topup-image-root", type=Path, action="append", help="extra image root (repeatable)"
    )
    q.add_argument(
        "--topup-candidates",
        type=Path,
        help="recorded dropped-candidate list (sha per line); the sample is drawn from it, not "
        "from file existence, and its sha256 goes into the audit record",
    )
    q.add_argument(
        "--topup-write-candidates",
        action="store_true",
        help="write --topup-candidates from the image files present now, then draw",
    )
    q.set_defaults(func=_guard(_cmd_audit_ingest))

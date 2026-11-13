"""``marinedata pool fetch`` (sampled download under a byte cap) and ``pool assemble``."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

from .pool_fetch import fetch_source, merge_status, rows_from_table
from .pool_fetch_guard import HostLocked

_UNITS = {"": 1, "K": 10**3, "M": 10**6, "G": 10**9}


def parse_bytes(text: str) -> int:
    """``15GB`` / ``500M`` / ``1234`` -> bytes (decimal units: the cap counts bytes on the wire)."""
    m = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*([KMG]?)B?\s*", text.upper())
    if not m:
        raise argparse.ArgumentTypeError(f"not a byte count: {text!r}")
    return int(float(m.group(1)) * _UNITS[m.group(2)])


def make_installer(specs_dir: Path, out: Path):  # type: ignore[no-untyped-def]
    """Per-source harvest enforcement from ``<specs_dir>/<source>.yaml`` (fail-closed)."""

    def install(source: str) -> None:
        from .adapters import _http
        from .adapters._auth import PangaeaAuth
        from .harvest.enforce import install_for_spec
        from .harvest.policy import PolicyMissing
        from .ingest_source import IngestSpec

        path = specs_dir / f"{source}.yaml"
        if not path.is_file():
            raise PolicyMissing(f"no ingest spec {path}")
        spec = IngestSpec.load(path)
        if not spec.harvest:
            raise PolicyMissing(f"{path}: no harvest block; refusing an unpoliced fetch")
        install_for_spec(spec, out, [])  # PolicyMissing / HarvestRefused before any request
        _http.set_auth_provider(PangaeaAuth() if spec.adapter.startswith("pangaea") else None)

    return install


def run_fetch(args: argparse.Namespace) -> int:
    out = Path(args.out)
    rows = rows_from_table(Path(args.selection), args.source)
    if not rows:
        print("no rows selected")
        return 2
    sources = sorted({r.source_id for r in rows})
    installer = make_installer(Path(args.specs), out)
    try:
        summaries = [
            fetch_source(
                s, [r for r in rows if r.source_id == s], out, args.max_bytes, installer=installer
            )
            for s in sources
        ]
    except HostLocked as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 3
    merge_status(out)
    for s in summaries:
        print(json.dumps(s, sort_keys=True))
    return 0 if all(s["failed"] == 0 and s["cap_reached"] == 0 for s in summaries) else 1


def run_assemble(args: argparse.Namespace) -> int:
    import numpy as np
    import pyarrow.parquet as pq

    from .curate.config import load_curation_config
    from .gates.pool_config import load_pool_config
    from .pool_assemble import (
        AssembleError,
        build_rows,
        find_table,
        inputs_digest,
        per_source_table,
        read_table_rows,
        write_pool_dir,
    )
    from .pool_attribution import AttributionError
    from .pool_stages import PROXY_COS, run_cascade_stage, run_dedup_decon
    from .registry import Registry

    pool = Path(args.pool_dir)
    status_path = pool / "fetch-status.parquet"
    if not status_path.is_file():
        print(f"pool assemble: no {status_path} (run `pool fetch` first)", file=sys.stderr)
        return 1
    try:
        status = [
            r for r in pq.read_table(status_path).to_pylist() if r["status"] != "not_in_shard"
        ]
        dirs = [Path(d) for d in args.metadata]
        tables = {}
        for sid in sorted({r["source_id"] for r in status}):
            ids = [r["item_id"] for r in status if r["source_id"] == sid]
            tables[sid] = read_table_rows(find_table(sid, dirs), ids)
        policy_path = pool / "harvest-policy.json"
        policy = (
            {r["host"]: r for r in json.loads(policy_path.read_text()).get("rows", [])}
            if policy_path.is_file()
            else {}
        )
        rows = build_rows(status, tables, Registry.load(), policy)
    except (AssembleError, AttributionError, OSError, KeyError) as exc:
        print(f"pool assemble: {exc}", file=sys.stderr)
        return 1
    pcfg = load_pool_config(args.pool_config)
    ccfg = load_curation_config(None)
    rows = run_cascade_stage(rows, pool, ccfg.cascade)
    eval_files = sorted(Path(args.eval_images).glob("*.png")) if args.eval_images else []
    rows, e_pool, e_eval, n_flags = run_dedup_decon(rows, pool, pcfg.ann_backend, eval_files)
    digest = inputs_digest(rows)
    heldout = (
        [k.strip() for k in Path(args.heldout_keys).read_text().splitlines() if k.strip()]
        if args.heldout_keys
        else []
    )
    context = {
        "labelled": [
            {"image_sha256": f"heldout-{k}", "split": "test", "group_keys": [k]} for k in heldout
        ],
        "audits": {},
        "privacy_scanned": None,  # not run: P6 fails honestly
        "inputs_digest": digest,
        "dedup_run": {
            "ann_backend": pcfg.ann_backend,
            "inputs_digest": digest,
            "decon": True,
            "embedding": "phash256-proxy (SSCD weights not used; SSCD stage skipped)",
            "proxy_min_cos": PROXY_COS,
            "eval_images": len(eval_files),
        },
        "eval_ids": [p.name for p in eval_files],
    }
    np.save(pool / "pool-emb.npy", e_pool)
    np.save(pool / "eval-emb.npy", e_eval)
    write_pool_dir(pool, rows, context)
    table = per_source_table(rows)
    print(json.dumps({"sources": table, "decon_flags": n_flags}, indent=1, sort_keys=True))
    return 0


def add_pool_subparser(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("pool", help="Pretrain-pool helpers")
    psub = p.add_subparsers(dest="pool_command", required=True)
    q = psub.add_parser("fetch", help="Download a sampled selection under a hard byte cap")
    q.add_argument("--selection", required=True, help="parquet: source_id,item_id,url,member,kind")
    q.add_argument("--out", required=True, help="pool directory (also holds harvest-policy.json)")
    q.add_argument("--max-bytes", required=True, type=parse_bytes, help="per source, e.g. 3GB")
    q.add_argument("--source", action="append", help="only this source_id (repeatable)")
    q.add_argument("--specs", default="registry/ingest-specs", help="ingest spec directory")
    q.set_defaults(func=run_fetch)
    a = psub.add_parser(
        "assemble",
        help="fetch-status + metadata tables -> pool.parquet / pool-context.json / embeddings",
    )
    a.add_argument("--pool-dir", required=True, help="the `pool fetch --out` directory")
    a.add_argument(
        "--metadata",
        action="append",
        required=True,
        metavar="DIR",
        help="directory of metadata-<source>.parquet (repeatable; first match wins)",
    )
    a.add_argument("--eval-images", default=None, metavar="DIR", help="*.png decon eval images")
    a.add_argument("--heldout-keys", default=None, metavar="FILE", help="held-out group keys")
    a.add_argument(
        "--pool-config", default=None, metavar="YAML", help="default: registry/pool.yaml"
    )
    a.set_defaults(func=run_assemble)

"""IMOS AUV first-wave tooling (r34/r35): ``manifest``, ``pilot``, ``wave`` and ``select``.

  pool_imos_w1.py manifest OUT_DIR REPORT_TSV
  pool_imos_w1.py pilot    OUT_DIR REPORT_DIR [--n 3000]
  pool_imos_w1.py wave     OUT_DIR [--n 40000]
  pool_imos_w1.py select   OUT_DIR POOL_D_DIR REPORT_DIR

One process, at most 4 requests/s over listing and GETs together (pool_imos_s3)."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from marinedata.pool_imos_manifest import (
    CAMPAIGNS,
    CAP_BYTES,
    Frame,
    list_campaign,
    rank_frames,
    region_for_campaign,
    summary_rows,
    truncate_at,
)
from marinedata.pool_imos_s3 import S3Client


def write_manifest(out: Path, ranked: list[Frame]) -> None:
    rows = [
        {"rank": i, **asdict(f), "region": region_for_campaign(f.campaign)}
        for i, f in enumerate(ranked)
    ]
    pq.write_table(pa.Table.from_pylist(rows), out / "manifest.parquet")


def read_manifest(out: Path) -> list[Frame]:
    fields = Frame.__dataclass_fields__
    rows = pq.read_table(out / "manifest.parquet").to_pylist()
    return [Frame(**{k: r[k] for k in fields}) for r in sorted(rows, key=lambda r: r["rank"])]


def run_manifest(out: Path, report: Path) -> int:
    out.mkdir(parents=True, exist_ok=True)
    client = S3Client()
    frames: list[Frame] = []
    t0 = time.time()
    for camp in CAMPAIGNS:
        got = list_campaign(client, camp)
        frames += got
        print(
            f"{camp}: {len(got)} frames, {client.requests} requests, {time.time() - t0:.0f}s",
            flush=True,
        )
    ranked_all = rank_frames(frames)
    ranked = truncate_at(ranked_all, CAP_BYTES)
    write_manifest(out, ranked)
    rows = summary_rows(ranked, frames)
    cols = ["kind", "name", "dives", "frames", "gb", "frames_before_cap"]
    with report.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, delimiter="\t")
        w.writeheader()
        w.writerows(rows)
    print(
        json.dumps(
            {
                "requests": client.requests,
                "wire_mb": client.wire_bytes / 1e6,
                "secs": time.time() - t0,
                "all_frames": len(frames),
                "ranked": len(ranked),
            }
        )
    )
    return 0


def contact_sheet(
    rows: list[dict], pool: Path, path: Path, cols: int, tile: int, label: bool
) -> None:
    from PIL import Image, ImageDraw

    pad = 14 if label else 0
    n = len(rows)
    sheet = Image.new("RGB", (cols * tile, ((n + cols - 1) // cols) * (tile + pad)), "white")
    draw = ImageDraw.Draw(sheet)
    for i, r in enumerate(rows):
        x, y = (i % cols) * tile, (i // cols) * (tile + pad)
        with Image.open(pool / r["image_path"]) as im:
            im = im.convert("RGB")
            im.thumbnail((tile, tile))
            sheet.paste(im, (x, y + pad))
        if label:
            draw.text((x + 2, y + 1), str(r["excluded_reason"])[:30], fill="black")
    sheet.save(path, quality=72, optimize=True)


def run_pilot(out: Path, report: Path, n: int) -> int:
    import random
    from collections import Counter

    import numpy as np

    from marinedata.curate.config import load_curation_config
    from marinedata.curate.pool_plan import load_plan
    from marinedata.pool_embed import sscd_embed_fn
    from marinedata.pool_fetch_resize import ResizeSpec
    from marinedata.pool_imos_pilot import (
        apply_low_vis,
        dup_vs_pool,
        fetch_ranked,
        outcome,
    )
    from marinedata.pool_privacy import run_privacy_stage
    from marinedata.pool_stages import run_cascade_stage, run_dedup_decon

    home, repo = Path.home(), Path(__file__).resolve().parents[1]
    pilot = out / "pilot"
    pilot.mkdir(parents=True, exist_ok=True)
    frames = read_manifest(out)[:n]
    client = S3Client()
    t0 = time.time()
    rows = fetch_ranked(
        client, frames, pilot, ResizeSpec(1024, 90), int(30e9), pilot / "fetch-status.jsonl"
    )
    wall = time.time() - t0
    if (pilot / "fetch-timing.json").exists():  # a resumed run keeps the first run's numbers
        timing = json.loads((pilot / "fetch-timing.json").read_text())
    else:
        timing = {"wall_s": wall, "requests": client.requests, "wire_bytes": client.wire_bytes}
        (pilot / "fetch-timing.json").write_text(json.dumps(timing))
    W = home / ".cache/marinedata/weights"
    rows = run_cascade_stage(rows, pilot, load_curation_config(None).cascade)
    embed = sscd_embed_fn(W / "sscd_disc_mixup.torchscript.pt")
    ev = sorted((home / ".cache/marinedata/coralscapes/images").glob("*.png"))
    rows, emb, _, n_decon = run_dedup_decon(rows, pilot, "exact", ev, embed, 0.75, 0.75)
    pool_c = home / ".cache/marinedata/pool-c"
    kept = np.array(
        [
            r is None or r == ""
            for r in pq.read_table(pool_c / "pool.parquet", columns=["excluded_reason"])
            .column(0)
            .to_pylist()
        ]
    )
    ref = np.load(pool_c / "pool-emb.npy", mmap_mode="r")[kept]
    rows = dup_vs_pool(rows, emb, np.asarray(ref), 0.75)
    rows, scanned, _ = run_privacy_stage(
        rows, pilot, W / "face_detection_yunet_2023mar.onnx", W, False
    )
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "lowvis", repo / "scripts/pool_lowvis_features.py"
    )
    lv = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lv)
    rule = load_plan(repo / "registry/pool-plans/plan-c.yaml")["low_visibility_rules"][
        "seatizen-sessions"
    ]
    feats = {}
    for r in rows:
        if r["status"] == "fetched" and not r["excluded_reason"]:
            f = lv.features(str(pilot / r["image_path"]))
            if f is not None:
                feats[r["image_sha256"]] = {"rms_contrast": f[0], "laplacian_var": f[1]}
    rows = apply_low_vis(rows, rule, feats)
    pq.write_table(
        pa.Table.from_pylist(
            [{k: v for k, v in r.items() if k != "curation_reasons"} for r in rows]
        ),
        pilot / "pilot-rows.parquet",
    )
    fetched = [r for r in rows if r["status"] == "fetched"]
    by_camp: dict[str, list[int]] = {}
    for r in fetched:
        by_camp.setdefault(r["campaign"], []).append(r["wire_bytes"])
    summary = {
        "frames": len(rows),
        "fetched": len(fetched),
        "outcomes": dict(Counter(outcome(r) for r in rows)),
        "outcomes_detail": dict(
            Counter(
                str(r["excluded_reason"] or "kept")
                for r in rows
                if outcome(r) in {"cascade", "dup", "fetch_failed"}
            )
        ),
        "decon_flags": n_decon,
        "wire_mb_per_frame_by_campaign": {
            c: round(sum(v) / len(v) / 1e6, 3) for c, v in sorted(by_camp.items())
        },
        "wire_mb_per_frame": round(sum(r["wire_bytes"] for r in fetched) / len(fetched) / 1e6, 3),
        "stored_mb_per_frame": round(
            sum(r["stored_bytes"] for r in fetched) / len(fetched) / 1e6, 4
        ),
        "stored_total_gb": round(sum(r["stored_bytes"] for r in fetched) / 1e9, 3),
        "wall_s": round(timing["wall_s"], 1),
        "requests": timing["requests"],
        "effective_req_per_s": round(timing["requests"] / timing["wall_s"], 2),
        "privacy_scanned": scanned,
    }
    (pilot / "pilot-summary.json").write_text(json.dumps(summary, indent=1, sort_keys=True))
    rng = random.Random(0)
    good = [r for r in rows if r["status"] == "fetched" and not r["excluded_reason"]]
    bad = [r for r in rows if r["status"] == "fetched" and r["excluded_reason"]]
    report.mkdir(parents=True, exist_ok=True)
    contact_sheet(
        rng.sample(good, min(60, len(good))), pilot, report / "r34-kept.jpg", 10, 190, False
    )
    contact_sheet(
        rng.sample(bad, min(30, len(bad))), pilot, report / "r34-dropped.jpg", 6, 250, True
    )
    print(json.dumps(summary, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("manifest")
    m.add_argument("out", type=Path)
    m.add_argument("report", type=Path)
    w = sub.add_parser("wave", help="first N ranked frames + chain + pool table (r35)")
    w.add_argument("out", type=Path)
    w.add_argument("--n", type=int, default=40000)
    s_ = sub.add_parser("select", help="plan-d selection, audit sample, grids, wave-summary.json")
    s_.add_argument("out", type=Path)
    s_.add_argument("pool_d", type=Path)
    s_.add_argument("report_dir", type=Path)
    p = sub.add_parser("pilot")
    p.add_argument("out", type=Path)
    p.add_argument("report", type=Path)
    p.add_argument("--n", type=int, default=3000)
    a = ap.parse_args()
    if a.cmd in {"wave", "select"}:
        from marinedata.pool_imos_wave_run import run_select, run_wave, write_summary

        repo = Path(__file__).resolve().parents[1]
        if a.cmd == "wave":
            print(json.dumps(run_wave(a.out, repo, a.n), indent=1, sort_keys=True))
        else:
            stats = json.loads((a.out / "wave/wave-stats.json").read_text())
            sel = run_select(a.out, repo, a.pool_d, a.report_dir)
            write_summary(a.out, stats, sel)
            print(json.dumps(sel, indent=1, sort_keys=True))
        sys.exit(0)
    if a.cmd == "pilot":
        sys.exit(run_pilot(a.out, a.report, a.n))
    if a.cmd == "manifest":
        sys.exit(run_manifest(a.out, a.report))

"""Fit + evaluate the seatizen low-visibility rule on the P5-marked items (r24).

Marked items are split by session (seeded hash) into fit / eval halves. Candidate rules: one
feature >= t, or two features both >= their thresholds (thresholds from feature quantiles). The
chosen rule maximises the number of kept fit items subject to reef >= min_reef (over decided
items, unsure excluded) and unsure <= max_unsure (share of kept). Prints JSON; writes
``POOL_DIR/lowvis-rule.json``.
Usage: pool_lowvis_fit.py POOL_DIR [--seed 0] [--min-reef 0.95] [--max-unsure 0.10]
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

FEATS = ("rms_contrast", "laplacian_var", "saturation_spread")


def split_half(session: str, seed: int) -> str:
    h = hashlib.sha256(f"{seed}:{session}".encode()).digest()[0]
    return "fit" if h % 2 == 0 else "eval"


def stats(verdicts: np.ndarray, keep: np.ndarray) -> dict[str, float | int]:
    v = verdicts[keep]
    n = len(v)
    reef, unsure = int((v == "reef").sum()), int((v == "unsure").sum())
    decided = n - unsure
    return {
        "kept": n,
        "reef": reef,
        "unsure": unsure,
        "reef_decided": reef / decided if decided else float("nan"),
        "reef_all": reef / n if n else float("nan"),
        "unsure_share": unsure / n if n else float("nan"),
    }


def ok(s: dict[str, float | int], min_reef: float, max_unsure: float) -> bool:
    return s["kept"] > 0 and s["reef_decided"] >= min_reef and s["unsure_share"] <= max_unsure


def candidates(x: dict[str, np.ndarray]):
    qs = np.linspace(0.0, 0.95, 20)
    th = {f: np.unique(np.quantile(x[f], qs)) for f in FEATS}
    yield {}
    for f in FEATS:
        for t in th[f]:
            yield {f: float(t)}
    for f, g in itertools.combinations(FEATS, 2):
        for t, u in itertools.product(th[f][::2], th[g][::2]):
            yield {f: float(t), g: float(u)}


def passes(rule: dict[str, float], x: dict[str, np.ndarray]) -> np.ndarray:
    keep = np.ones(len(next(iter(x.values()))), dtype=bool)
    for f, t in rule.items():
        keep &= x[f] >= t
    return keep


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("pool", type=Path)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-reef", type=float, default=0.95)
    ap.add_argument("--max-unsure", type=float, default=0.10)
    a = ap.parse_args()
    feats = {
        r["image_sha256"]: r
        for r in pq.read_table(a.pool / "lowvis-features-seatizen-sessions.parquet").to_pylist()
    }
    with (a.pool / "audits" / "seatizen-sessions.tsv").open() as fh:
        sheet = [r for r in csv.DictReader(fh, delimiter="\t") if r["item_id"] in feats]
    half = np.array([split_half(r["session"], a.seed) for r in sheet])
    verdict = np.array([r["verdict"] for r in sheet])
    x = {f: np.array([feats[r["item_id"]][f] for r in sheet]) for f in FEATS}
    fit = half == "fit"
    xf = {f: v[fit] for f, v in x.items()}
    best, curve = None, []
    for rule in candidates(xf):
        s = stats(verdict[fit], passes(rule, xf))
        curve.append((rule, s))
        if ok(s, a.min_reef, a.max_unsure) and (best is None or s["kept"] > best[1]["kept"]):
            best = (rule, s)
    res = {
        "seed": a.seed,
        "n_marked": len(sheet),
        "sessions": {
            h: len({r["session"] for r, k in zip(sheet, half, strict=True) if k == h})
            for h in ("fit", "eval")
        },
        "items": {h: int((half == h).sum()) for h in ("fit", "eval")},
        "no_filter": {
            h: stats(verdict[half == h], np.ones(int((half == h).sum()), bool))
            for h in ("fit", "eval")
        },
        "min_reef": a.min_reef,
        "max_unsure": a.max_unsure,
    }
    if best is None:
        res["rule"] = None
        top = sorted(curve, key=lambda c: -(c[1]["reef_decided"] if c[1]["kept"] >= 20 else 0))[:5]
        res["best_fit_reef_decided_kept_ge20"] = [dict(rule=r, **s) for r, s in top]
    else:
        ev = ~fit
        xe = {f: v[ev] for f, v in x.items()}
        res["rule"] = best[0]
        res["fit"] = best[1]
        res["eval"] = stats(verdict[ev], passes(best[0], xe))
        res["eval_meets_bar"] = ok(res["eval"], a.min_reef, a.max_unsure)
    # fit curve of the best single feature, for the report
    res["curve_fit"] = [dict(rule=r, **s) for r, s in curve if len(r) == 1 and s["kept"] > 0][::6]
    res["source"] = "seatizen-sessions"  # the source the rule was fitted on
    (a.pool / "lowvis-rule.json").write_text(
        json.dumps(res, indent=1, sort_keys=True, default=float)
    )
    print(
        json.dumps(
            {k: v for k, v in res.items() if k != "curve_fit"},
            indent=1,
            sort_keys=True,
            default=float,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

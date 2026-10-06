"""T4 fixed recipe: train the frozen T1 recipe on a team's ``selection.csv``, predict the T1 points.

The recipe is FIXED. ``FIXED_CONFIG`` below is pinned by ``FIXED_CONFIG_SHA256`` and the script
refuses to run if either drifts, so every team is scored with the same model. Teams change the DATA
(which images/points are kept, which labels are corrected), never this file.

    uv run python -m starter.t4_train_fixed --root DATA --selection selection.csv --out runs/t4

Selection schema: see ``scoring.schemas.validate_selection``. Unlisted training images are kept.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

from scoring.schemas import raise_if, read_csv, validate_selection

from .baseline_t1 import T1Config, run_t1
from .features import pick_device
from .load_data import T1ImageDataset

FIXED_CONFIG = T1Config(
    backbone="resnet18",
    weights="imagenet",
    patch_px=112,
    out_px=112,
    epochs=40,
    lr=1e-3,
    batch=512,
    weight_decay=1e-4,
    seed=0,
    max_images=None,
)
FIXED_CONFIG_SHA256 = "308abc51f63be42ebafb88ad1028c391dae5c0a8768639fe263d902bf0fa6e6f"


def config_digest(cfg: T1Config = FIXED_CONFIG) -> str:
    return hashlib.sha256(json.dumps(asdict(cfg), sort_keys=True).encode()).hexdigest()


def run_fixed(
    root,
    classes_path,
    selection_path,
    out_dir,
    device,
    cfg: T1Config = FIXED_CONFIG,
    config="coral-points",
    flavour="open",
):
    if config_digest(cfg) != FIXED_CONFIG_SHA256:
        raise RuntimeError(
            "the T4 recipe is frozen: config digest does not match FIXED_CONFIG_SHA256"
        )
    selection = read_csv(selection_path) if selection_path else None
    if selection is not None:
        train = T1ImageDataset(root, "train", classes_path, None, config, flavour)
        points = [(img, p[0]) for img, pts in train.points.items() for p in pts]
        raise_if(validate_selection(selection, train.points.keys(), train.class_names, points))
    return run_t1(
        root,
        classes_path,
        out_dir,
        cfg,
        device,
        selection=selection,
        config=config,
        flavour=flavour,
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", required=True)
    ap.add_argument("--classes", help="class file (default: <root>/t1_classes.json)")
    ap.add_argument("--selection", help="selection.csv (omit = the full training set)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="auto")
    ap.add_argument(
        "--config", default="coral-points", help="dataset config (T4 trains on the T1 config)"
    )
    ap.add_argument(
        "--flavour", default="open", choices=["open", "full"], help="open repo only, or open + nc"
    )
    args = ap.parse_args(argv)
    metrics = run_fixed(
        args.root,
        args.classes,
        args.selection,
        args.out,
        pick_device(args.device),
        config=args.config,
        flavour=args.flavour,
    )
    val = metrics.get("validation")
    if val:
        print(f"validation macro_f1={val['macro_f1']:.3f} (fixed config {config_digest()[:12]})")
    print(f"predictions: {Path(args.out) / 'submission_t1.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

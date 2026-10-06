"""T1 baseline: frozen backbone, patch features at each point, linear head, cover per image.

    uv run python -m starter.baseline_t1 --root DATA --out runs/t1 [--weights imagenet]

Writes ``submission_t1.csv`` (+ ``cover_t1.csv``) for the test split (validation if there is no
test split) and ``metrics_val.json`` (the official T1 metrics on the validation split).
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from scoring.schemas import write_submission_meta
from scoring.score_t1 import score_t1

from .features import build_backbone, pick_device, point_features
from .load_data import T1ImageDataset


@dataclass(frozen=True)
class T1Config:
    backbone: str = "resnet18"
    weights: str = "imagenet"
    patch_px: int = 112
    out_px: int = 112
    epochs: int = 30
    lr: float = 1e-3
    batch: int = 512
    weight_decay: float = 1e-4
    seed: int = 0
    max_images: int | None = None  # cap per split, for quick experiments


def featurize(ds: T1ImageDataset, backbone, cfg: T1Config, device):
    """-> (features (P,D), labels (P,), image_ids, point_ids, xy) over every point in ``ds``."""
    feats, labels, image_ids, point_ids = [], [], [], []
    n = len(ds) if cfg.max_images is None else min(len(ds), cfg.max_images)
    for i in range(n):
        item = ds[i]
        feats.append(
            point_features(backbone, item["image"], item["xy"], cfg.patch_px, cfg.out_px, device)
        )
        labels.append(item["labels"])
        image_ids += [item["image_id"]] * len(item["labels"])
        point_ids += item["point_ids"]
    return np.concatenate(feats), np.concatenate(labels), image_ids, point_ids


class LinearProbe(nn.Module):
    def __init__(self, dim: int, n_classes: int, mean: torch.Tensor, std: torch.Tensor):
        super().__init__()
        self.register_buffer("mean", mean)
        self.register_buffer("std", std)
        self.fc = nn.Linear(dim, n_classes)

    def forward(self, x):
        return self.fc((x - self.mean) / self.std)


def train_head(
    feats: np.ndarray, labels: np.ndarray, n_classes: int, cfg: T1Config, device
) -> LinearProbe:
    keep = labels >= 0
    x = torch.from_numpy(feats[keep]).to(device)
    y = torch.from_numpy(labels[keep]).to(device)
    if len(y) == 0:
        raise ValueError("no labelled training points (check the class file and the selection)")
    torch.manual_seed(cfg.seed)
    head = LinearProbe(x.shape[1], n_classes, x.mean(0), x.std(0) + 1e-6).to(device)
    counts = torch.bincount(y, minlength=n_classes).float().clamp(min=1)
    weight = (len(y) / (n_classes * counts)).sqrt()  # mild rebalancing: the metric is macro-F1
    loss_fn = nn.CrossEntropyLoss(weight=weight)
    opt = torch.optim.AdamW(head.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    gen = torch.Generator().manual_seed(cfg.seed)
    for _ in range(cfg.epochs):
        for idx in torch.randperm(len(y), generator=gen).split(cfg.batch):
            idx = idx.to(device)
            opt.zero_grad()
            loss_fn(head(x[idx]), y[idx]).backward()
            opt.step()
    return head.eval()


@torch.no_grad()
def predict(head: LinearProbe, feats: np.ndarray, device) -> np.ndarray:
    return head(torch.from_numpy(feats).to(device)).argmax(1).cpu().numpy()


def prediction_rows(image_ids, point_ids, pred_idx, class_names) -> list[dict]:
    return [
        {"image_id": i, "point_id": p, "pred_class": class_names[c]}
        for i, p, c in zip(image_ids, point_ids, pred_idx, strict=True)
    ]


def cover_rows(rows: list[dict], class_names) -> list[dict]:
    """Per-image cover fractions derived from point predictions."""
    by_image: dict[str, list[str]] = {}
    for r in rows:
        by_image.setdefault(r["image_id"], []).append(r["pred_class"])
    return [
        {"image_id": img, **{c: preds.count(c) / len(preds) for c in class_names}}
        for img, preds in by_image.items()
    ]


def write_csv(path: Path, rows: list[dict], columns) -> None:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(columns))
        w.writeheader()
        w.writerows(rows)


def reference_rows(image_ids, point_ids, xy_labels, class_names) -> list[dict]:
    return [
        {"image_id": i, "point_id": p, "x": 0, "y": 0, "label": class_names[int(lab)]}
        for i, p, lab in zip(image_ids, point_ids, xy_labels, strict=True)
        if lab >= 0
    ]


def run_t1(
    root,
    classes_path,
    out_dir,
    cfg: T1Config,
    device,
    selection=None,
    predict_split="test",
    config="coral-points",
    flavour="open",
):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    write_submission_meta(out, [config], flavour)
    backbone, _ = build_backbone(cfg.backbone, cfg.weights, device)
    train = T1ImageDataset(root, "train", classes_path, selection, config, flavour)
    names = train.class_names
    f_tr, y_tr, _, _ = featurize(train, backbone, cfg, device)
    head = train_head(f_tr, y_tr, len(names), cfg, device)

    metrics: dict = {"config": asdict(cfg)}
    try:
        val = T1ImageDataset(root, "validation", classes_path, None, config, flavour)
    except ValueError:
        val = None
    if val is not None:
        f_va, y_va, img_va, pid_va = featurize(val, backbone, cfg, device)
        ref = reference_rows(img_va, pid_va, y_va, names)
        keep = y_va >= 0
        sub = prediction_rows(
            np.array(img_va)[keep], np.array(pid_va)[keep], predict(head, f_va[keep], device), names
        )
        metrics["validation"] = score_t1(ref, sub, None, names)
        (out / "metrics_val.json").write_text(json.dumps(metrics, indent=2))

    try:
        target = T1ImageDataset(root, predict_split, classes_path, None, config, flavour)
    except ValueError:
        target = val
    if target is not None:
        f_te, _, img_te, pid_te = featurize(target, backbone, cfg, device)
        rows = prediction_rows(img_te, pid_te, predict(head, f_te, device), names)
        write_csv(out / "submission_t1.csv", rows, ("image_id", "point_id", "pred_class"))
        write_csv(out / "cover_t1.csv", cover_rows(rows, names), ("image_id", *names))
    return metrics


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", required=True)
    ap.add_argument("--classes", help="class file (default: <root>/t1_classes.json)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--config", default="coral-points", help="dataset config (T1 = coral-points)")
    ap.add_argument(
        "--flavour", default="open", choices=["open", "full"], help="open repo only, or open + nc"
    )
    ap.add_argument("--backbone", default=T1Config.backbone)
    ap.add_argument("--weights", default=T1Config.weights, choices=["imagenet", "none"])
    ap.add_argument("--epochs", type=int, default=T1Config.epochs)
    ap.add_argument("--max-images", type=int, default=None)
    args = ap.parse_args(argv)
    cfg = T1Config(
        backbone=args.backbone, weights=args.weights, epochs=args.epochs, max_images=args.max_images
    )
    metrics = run_t1(
        args.root,
        args.classes,
        args.out,
        cfg,
        pick_device(args.device),
        config=args.config,
        flavour=args.flavour,
    )
    val = metrics.get("validation")
    if val:
        print(f"validation macro_f1={val['macro_f1']:.3f} cover_mae={val['cover_mae']:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""T3 baseline: torchvision Faster R-CNN (MobileNetV3-FPN) or RetinaNet (ResNet50-FPN).

    uv run python -m starter.baseline_t3 --root DATA --out runs/t3 --arch fasterrcnn

Writes ``submission_t3.csv`` for the test split (validation if there is no test split) and
``metrics_val.json`` (official T3 metrics on the validation split). Both models are BSD-licensed
torchvision code; ``--weights imagenet`` loads the official ImageNet backbone.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision.models import detection

from scoring.schemas import write_submission_meta
from scoring.score_t3 import score_t3

from .baseline_t1 import write_csv
from .features import pick_device
from .load_data import T3DetectionDataset, collate_detection

COLUMNS = ("image_id", "label", "score", "x_min", "y_min", "x_max", "y_max")


def build_model(arch: str, n_classes: int, weights: str, min_size: int, max_size: int):
    backbone = "DEFAULT" if weights == "imagenet" else None
    kw = dict(
        weights=None,
        weights_backbone=backbone,
        num_classes=n_classes + 1,
        min_size=min_size,
        max_size=max_size,
    )
    if arch == "fasterrcnn":
        return detection.fasterrcnn_mobilenet_v3_large_fpn(box_score_thresh=0.05, **kw)
    if arch == "retinanet":
        return detection.retinanet_resnet50_fpn(score_thresh=0.05, **kw)
    raise ValueError(f"unknown arch {arch!r}; use fasterrcnn or retinanet")


def train(model, ds, epochs: int, batch: int, lr: float, device, seed: int = 0) -> None:
    torch.manual_seed(seed)
    loader = DataLoader(ds, batch_size=batch, shuffle=True, collate_fn=collate_detection)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=1e-4)
    model.train().to(device)
    for _ in range(epochs):
        for images, targets in loader:
            images = [im.to(device) for im in images]
            tg = [{k: v.to(device) for k, v in t.items() if k != "image_id"} for t in targets]
            loss = sum(model(images, tg).values())
            opt.zero_grad()
            loss.backward()
            opt.step()


@torch.no_grad()
def detect(model, ds, class_names, device, batch: int = 4) -> list[dict]:
    model.eval().to(device)
    rows = []
    for images, targets in DataLoader(ds, batch_size=batch, collate_fn=collate_detection):
        outs = model([im.to(device) for im in images])
        for t, o in zip(targets, outs, strict=True):
            for b, lab, s in zip(
                o["boxes"].cpu(), o["labels"].cpu(), o["scores"].cpu(), strict=True
            ):
                x0, y0, x1, y1 = (round(float(v), 2) for v in b)
                rows.append(
                    {
                        "image_id": t["image_id"],
                        "label": class_names[int(lab) - 1],
                        "score": round(float(s), 4),
                        "x_min": x0,
                        "y_min": y0,
                        "x_max": x1,
                        "y_max": y1,
                    }
                )
    return rows


def reference_rows(ds: T3DetectionDataset) -> list[dict]:
    rows = []
    for rec in ds.records:
        w, h = rec.open().size
        boxes = [b for b in ds.boxes.get(rec.image_id, []) if b[0] in ds.class_to_idx]
        if not boxes:
            rows.append(
                {
                    "image_id": rec.image_id,
                    "label": "",
                    "x_min": 0,
                    "y_min": 0,
                    "x_max": 0,
                    "y_max": 0,
                }
            )
        rows += [
            {
                "image_id": rec.image_id,
                "label": lab,
                "x_min": x0 * w,
                "y_min": y0 * h,
                "x_max": x1 * w,
                "y_max": y1 * h,
            }
            for lab, x0, y0, x1, y1 in boxes
        ]
    return rows


def run_t3(
    root,
    classes_path,
    out_dir,
    arch,
    weights,
    epochs,
    batch,
    lr,
    min_size,
    max_size,
    device,
    predict_split="test",
    max_images=None,
    config="fish-boxes",
    flavour="open",
):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    write_submission_meta(out, [config], flavour)
    train_ds = T3DetectionDataset(root, "train", classes_path, True, config, flavour)
    if max_images:
        train_ds.records = train_ds.records[:max_images]
    names = train_ds.class_names
    model = build_model(arch, len(names), weights, min_size, max_size)
    train(model, train_ds, epochs, batch, lr, device)
    metrics: dict = {"arch": arch, "classes": names}
    try:
        val = T3DetectionDataset(root, "validation", classes_path, False, config, flavour)
        if max_images:
            val.records = val.records[:max_images]
        metrics["validation"] = score_t3(
            reference_rows(val), detect(model, val, names, device), names
        )
        (out / "metrics_val.json").write_text(json.dumps(metrics, indent=2))
    except ValueError:
        val = None
    try:
        target = T3DetectionDataset(root, predict_split, classes_path, False, config, flavour)
        if max_images:
            target.records = target.records[:max_images]
    except ValueError:
        target = val
    if target is not None:
        write_csv(out / "submission_t3.csv", detect(model, target, names, device), COLUMNS)
    return metrics


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", required=True)
    ap.add_argument(
        "--classes", help="class file (default: <root>/t3_classes.json, else from train boxes)"
    )
    ap.add_argument("--out", required=True)
    ap.add_argument("--arch", default="fasterrcnn", choices=["fasterrcnn", "retinanet"])
    ap.add_argument("--weights", default="imagenet", choices=["imagenet", "none"])
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--min-size", type=int, default=640)
    ap.add_argument("--max-size", type=int, default=1024)
    ap.add_argument("--max-images", type=int, default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--config", default="fish-boxes", help="dataset config (T3 = fish-boxes)")
    ap.add_argument(
        "--flavour", default="open", choices=["open", "full"], help="open repo only, or open + nc"
    )
    a = ap.parse_args(argv)
    m = run_t3(
        a.root,
        a.classes,
        a.out,
        a.arch,
        a.weights,
        a.epochs,
        a.batch,
        a.lr,
        a.min_size,
        a.max_size,
        pick_device(a.device),
        max_images=a.max_images,
        config=a.config,
        flavour=a.flavour,
    )
    if "validation" in m:
        v = m["validation"]
        print(f"validation map50={v['map50']:.3f} count_mae={v['count_mae']:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

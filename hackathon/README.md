# ReefSupport Hackathon v0

ReefSupport builds open data and tools for coral-reef monitoring: survey photos, point and box labels from many
projects, harmonised into one open dataset. In this hackathon you turn that data into better reef-monitoring models.

Everest Analytics MSc AI/data teams, kickoff **Thu 2026-10-08**, 10 weeks.

## Tracks

| | T1 Coral cover | T3 Fish and fauna | T4 Data-centric |
|---|---|---|---|
| Task | Classify benthic points into functional groups; derive % cover per image | Detect and count fish/fauna | Improve the T1 *training data*; the model is fixed |
| Input | Survey photo + point locations (`test_points.csv`, x,y in 0-1) | Photo | Official T1 training set |
| Output | `submission_t1.csv` (+ optional `cover_t1.csv`) | `submission_t3.csv` | `selection.csv` |
| Metric | **macro-F1** over points (rank), cover MAE in percentage points | **mAP@0.5** (COCO 101-point), count MAE | Macro-F1 of the fixed model trained on your selection |
| Test set | Hidden, from **unseen sites** (the generalisation track) | Hidden | Same hidden T1 test |

**Submission formats** (CSV, UTF-8, header row; validators in `scoring/schemas.py`):

* T1 `submission_t1.csv`: `image_id,point_id,pred_class` - one row per test point, `pred_class` a class name from
  `t1_classes.json`. Optional `cover_t1.csv`: `image_id` + one column per class with fractions in [0,1]; if you
  omit it, cover is derived from your point predictions.
* T3 `submission_t3.csv`: `image_id,label,score,x_min,y_min,x_max,y_max` - pixels, origin top-left, score in [0,1].
  Count MAE uses detections with score >= 0.5, so calibrate your scores.
* Every track also needs `submission_meta.json` (see Licence summary; sample in `codabench/starting_kit/`).
* T4 `selection.csv`: `image_id,keep[,point_id,relabel]`. A row with empty `point_id` applies to the image
  (`keep=0` drops it); a row with a `point_id` drops (`keep=0`) or relabels (`relabel=<class>`) that one point.
  Unlisted images and points are kept. You may only reference official training images/points: no new data.

Metric details: the hidden test is annotated for **hard coral (HC) and soft coral (SC) only**, so `macro_f1` =
unweighted mean of the F1 of HC and SC over the labelled hidden points (points labelled `-1` are ignored; predicting
any other class on a labelled HC/SC point counts as an error). A missing prediction counts as wrong, and every test
point must still be predicted. `cover_mae` = mean over images and over HC and SC of |predicted - true cover| in
percentage points, cover = fraction of ALL the image's points (the `-1` ones included), so true cover is a lower bound.
`map50` = AP at IoU 0.5 averaged over classes with reference boxes. Hand-computed examples are in
`tests/test_score_t1.py` and `tests/test_score_t3.py`. T4 uses the T1 metric.

## Data access

`<DATA_ACCESS>` *(the organiser fills this in before kickoff: download location, access/gating instructions,
checksum file).*

The public dataset ships ReefSupport data as named *configs* in two Hugging Face repos:

* **open** (`reefsupport/marine-data`): open licences, commercial use OK, CC-BY attribution per row.
* **nc** (`reefsupport/marine-data-nc`): non-commercial sources (e.g. MERMAID), gated: accept the terms to download.

Configs: domains (`coral`, `fish`, `reef`), `all` (default) and task cuts: **`coral-points` = T1**,
**`fish-boxes` = T3**. T4 uses the T1 training data (`coral-points`). `starter/load_data.py` takes `config=` and
`flavour=` (`open` = open repo only, `full` = open + nc), e.g.
`T1ImageDataset(root, "train", config="coral-points", flavour="open")`, with the baselines' `--config` and
`--flavour` flags. Download each repo into `<root>/open` and `<root>/nc`
(`hf download reefsupport/marine-data --repo-type dataset --local-dir <root>/open`, same for `-nc` into `<root>/nc`).
Each config is a set of Parquet files, images embedded:

```
data/<config>/<split>-00000-of-0000N.parquet   one row per image (train / validation / test)
  image {bytes, path}, image_sha256 (= image_id), source_id, split_group, split, license, attribution,
  upstream_id, upstream_url, lat, lon, depth_m, meow_realm, habitat, width, height,
  points [{x, y (0-1), label, t1_class}], boxes [{x_min, y_min, x_max, y_max (normalised 0-1 corners, xyxy, origin top-left), label}]
t1_classes.json                                the T1 class list - always read from this file, never hard-code it
```

Data notes:

* **Open coral = Coralscapes** (Apache-2.0): its points are sampled from dense masks and the open crosswalk has
  **no SC and no ALGAE points**. Soft coral for training comes from the **nc MERMAID** set (`flavour="full"`).
* MERMAID has no site field: its `split_group` is **per image** (`mermaid-aws/stem:<id>`), so validation on it is
  not an unseen-site proxy.
* The hidden test scores **HC and SC only**; MIL, ALGAE, ABIOTIC and OTHER_FAUNA are in the label space but not scored.
* Fish (T3) = **4 open sources**; `obsea-fish` is excluded.
* The hidden T1 test images come as a separate label-free folder (`metadata.parquet`, `images/`, `test_points.csv`):
  `T1ImageDataset(<folder>, "test", classes_path=..., config=None)` loads it.

`split` is `train`, `validation` or `test`. Test images have no labels. `split_group` (site/station) never spans
two splits, so validation scores are an honest proxy for the unseen-site test - keep it that way if you re-split.

## Licence summary

Every row has a **`license`** column and an `attribution` string; keep both if you show or redistribute images.
Per-row CC-BY attribution is required. **NC (non-commercial) configs are allowed for the hackathon, but only
for non-commercial use.** ND (no-derivatives) sources are provided as unmodified `verbatim` files: do not
modify or re-encode them. Pretrained weights must come from public sources (torchvision, timm); name them in
your write-up.

**Declare your training data.** Every submission includes `submission_meta.json` listing the configs and the
flavour it trained on: `{"training_data": {"configs": ["coral-points"], "flavour": "open"}}` (`open` = open repo
only, `full` = open + nc). The leaderboard marks **open-only** entries; only open-only entries are eligible for
ReefSupport adoption. The baselines write this file for you (`--flavour`); edit it by hand if you mix data.

## Rules

* No external labels for the hidden test images, and no hand-labelling the hidden test. No scraping them back out
  of the source projects.
* Declare your `training_data` honestly; claiming `open` while using nc rows disqualifies the entry.
* Do not probe the leaderboard beyond the submission limits; one final submission per track is what counts.
* Teams may use any public pretrained weights and any public code, with licences respected. The T4 recipe
  (`starter/t4_train_fixed.py`) is frozen: change the data, not the file.

## Timeline

| Week | Dates | What |
|---|---|---|
| 1 | Thu 2026-10-08 - Wed 10-14 | Kickoff, data download, starter kit, local validation |
| 2 | from Thu 2026-10-15 | **Leaderboard and submissions open** |
| 3-9 | | Iterate; organisers announce any rule clarifications on the channel |
| 10 | Thu 2026-12-10 - Wed 12-16 | Final week: last submissions, short write-up, results |

## Starter kit

```bash
cd hackathon
uv sync                                   # CPU, Apple MPS or CUDA is picked automatically
uv run python -m starter.baseline_t1 --root DATA --out runs/t1 [--flavour full]  # frozen backbone + linear probe
uv run python -m starter.baseline_t3 --root DATA --out runs/t3 --arch fasterrcnn   # or retinanet
uv run python -m starter.t4_train_fixed --root DATA --selection selection.csv --out runs/t4
uv run python -m scoring.score_t1 --reference ref.csv --submission runs/t1/submission_t1.csv   # local scoring
uv run pytest                             # loaders, scorers, validators, 3 smoke runs
```

* `starter/load_data.py`: `T1ImageDataset` (image + points + labels), `T1PointDataset` (patch per point),
  `T3DetectionDataset` (torchvision detection format).
* Baselines use permissive code only (torchvision, optional timm; no AGPL, no ultralytics). Each writes
  `metrics_val.json`, the official metrics on the validation split.
* The scoring code is numpy + stdlib only, identical to what the leaderboard runs.

## FAQ

**Which classes does T1 use?** The coarsest benthic level shared by every T1 source (functional groups);
see `t1_classes.json`.
**Can I train on the validation split?** Yes for your final model; the hidden test is separate.
**Do I need a GPU?** No for T1 and T4 baselines (minutes on a laptop CPU/MPS). T3 detection benefits from one.
**Why is the leaderboard score lower than my validation score?** The test comes from unseen sites; that gap is the point of T1.
**How does T4 get scored?** The organiser runs the fixed recipe on your `selection.csv`; the leaderboard only
validates the file and shows a summary until the organiser publishes scores.
**Where do I report a data problem?** Tell the organisers with image_id and source_id; the data is versioned.

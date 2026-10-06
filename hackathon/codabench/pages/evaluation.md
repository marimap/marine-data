# Evaluation

**T1** `submission_t1.csv`: `image_id,point_id,pred_class`, one row per test point. Optional `cover_t1.csv`
(`image_id` + one column per class, fractions in [0,1]); otherwise cover is derived from the points.
Metrics: macro-F1 over points (rank by this), cover MAE in percentage points.

**T3** `submission_t3.csv`: `image_id,label,score,x_min,y_min,x_max,y_max` (pixels). Metrics: mAP@0.5
(COCO 101-point), count MAE (detections with score >= 0.5 vs reference boxes, per image).

**T4** `selection.csv`: `image_id,keep[,point_id,relabel]`. An empty `point_id` row applies to the whole image
(`keep=0` drops it); a `point_id` row drops (`keep=0`) or relabels (`relabel=<class>`) one point. Unlisted
images and points are kept. Only official training images/points may appear. The organiser trains the fixed
recipe on your selection and scores the hidden test with the T1 metric.

Zip the file(s) at the zip root (no folder needed). Invalid files are rejected with the reason.

**Every submission** also contains `submission_meta.json`, declaring the data it trained on:
`{"training_data": {"configs": ["coral-points"], "flavour": "open"}}`. `flavour` is `open` (open-licence repo
only) or `full` (open + non-commercial repo). The leaderboard marks `open_only` entries; only those are
eligible for ReefSupport adoption. A missing or invalid file rejects the submission.

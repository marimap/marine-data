"""The Codabench scoring program (run exactly as the worker would) and the bundle builder."""

import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

CODABENCH = Path(__file__).resolve().parents[1] / "codabench"
HACK = CODABENCH.parent


def _stage_program(
    tmp_path: Path, track: str, ref_files: dict[str, str], res_files: dict[str, str]
):
    prog = tmp_path / "prog"
    shutil.copytree(CODABENCH / "scoring_program", prog)
    shutil.copytree(HACK / "scoring", prog / "scoring")
    inp = tmp_path / "input"
    (inp / "ref").mkdir(parents=True)
    (inp / "res" / "nested").mkdir(parents=True)  # a zipped folder must still be found
    (inp / "ref" / "track.txt").write_text(track)
    for name, text in ref_files.items():
        (inp / "ref" / name).write_text(text)
    meta = '{"training_data": {"configs": ["c"], "flavour": "open"}}'
    for name, text in {"submission_meta.json": meta, **res_files}.items():
        (inp / "res" / "nested" / name).write_text(text)
    return prog, inp


def _run(prog: Path, inp: Path, out: Path):
    return subprocess.run(
        [sys.executable, "score.py", str(inp), str(out)], cwd=prog, capture_output=True, text=True
    )


CLASSES = json.dumps({"classes": ["a", "b"]})
CLASSES_T1 = json.dumps({"classes": ["HC", "SC"]})
REF_T1 = "image_id,point_id,x,y,label\n1,p1,0,0,HC\n1,p2,0,0,SC\n1,p3,0,0,-1\n"


def test_score_program_t1(tmp_path):
    prog, inp = _stage_program(
        tmp_path, "T1", {"reference.csv": REF_T1, "classes.json": CLASSES_T1},
        {"submission_t1.csv": "image_id,point_id,pred_class\n1,p1,HC\n1,p2,HC\n1,p3,SC\n"},
    )  # fmt: skip
    r = _run(prog, inp, tmp_path / "out")
    assert r.returncode == 0, r.stderr
    scores = json.loads((tmp_path / "out" / "scores.json").read_text())
    # labelled points: HC p1 -> HC, SC p2 -> HC (p3 is -1, ignored): F1 HC 2/3, SC 0.
    # cover over all 3 points: HC true 1/3 pred 2/3, SC true 1/3 pred 1/3 -> (33.3 + 0) / 2 pp
    assert scores["macro_f1"] == pytest.approx(1 / 3)
    assert scores["cover_mae"] == pytest.approx(100 / 6)


def test_score_program_t3_and_t4(tmp_path):
    ref3 = "image_id,label,x_min,y_min,x_max,y_max\ni1,a,0,0,10,10\n"
    sub3 = "image_id,label,score,x_min,y_min,x_max,y_max\ni1,a,0.9,0,0,10,10\n"
    prog, inp = _stage_program(tmp_path / "t3", "T3", {"reference.csv": ref3, "classes.json": CLASSES},
                               {"submission_t3.csv": sub3})  # fmt: skip
    assert _run(prog, inp, tmp_path / "o3").returncode == 0
    assert json.loads((tmp_path / "o3" / "scores.json").read_text()) == {
        "map50": 1.0,
        "count_mae": 0.0,
        "open_only": 1,
    }
    sel = "image_id,keep,point_id,relabel\n1,0,,\n2,1,p1,SC\n"
    prog, inp = _stage_program(tmp_path / "t4", "T4",
                               {"reference.csv": REF_T1, "classes.json": CLASSES_T1, "train_image_ids.txt": "1\n2\n"},
                               {"selection.csv": sel})  # fmt: skip
    assert _run(prog, inp, tmp_path / "o4").returncode == 0
    s = json.loads((tmp_path / "o4" / "scores.json").read_text())
    assert (s["valid"], s["n_dropped_images"], s["n_relabelled"]) == (1, 1, 1)


def test_score_program_rejects_bad_and_placeholder(tmp_path):
    prog, inp = _stage_program(tmp_path / "a", "T1", {"reference.csv": REF_T1, "classes.json": CLASSES_T1},
                               {"submission_t1.csv": "image_id,point_id,pred_class\n1,p1,zzz\n"})  # fmt: skip
    r = _run(prog, inp, tmp_path / "o")
    assert r.returncode == 1 and "INVALID SUBMISSION" in r.stderr
    prog, inp = _stage_program(tmp_path / "b", "T1", {"reference.csv": "image_id,point_id,x,y,label\n",
                               "classes.json": '{"classes": []}'}, {"submission_t1.csv": "image_id,point_id,pred_class\n"})  # fmt: skip
    r = _run(prog, inp, tmp_path / "o2")
    assert r.returncode == 1 and "placeholder" in r.stderr


@pytest.mark.skipif(not shutil.which("zip"), reason="zip not installed")
def test_make_bundle(tmp_path):
    work = tmp_path / "hackathon"
    shutil.copytree(
        HACK,
        work,
        ignore=shutil.ignore_patterns(".venv", "dist", "__pycache__", ".pytest_cache", "runs"),
    )
    for t in ("t1", "t4"):  # a local bundle build may have left real (git-ignored) labels behind
        (work / "codabench" / f"reference_{t}" / "reference.csv").write_text(
            "image_id,point_id,x,y,label\n"
        )
    script = work / "codabench" / "make_bundle.sh"
    env = {**os.environ, "REF_SRC": str(tmp_path / "no-such-reference")}
    refused = subprocess.run(["bash", str(script)], capture_output=True, text=True, env=env)
    assert refused.returncode == 1 and "placeholder" in refused.stderr
    built = subprocess.run(
        ["bash", str(script), "--allow-placeholder"], capture_output=True, text=True, env=env
    )
    assert built.returncode == 0, built.stderr
    names = set(
        zipfile.ZipFile(
            work / "codabench" / "dist" / "reefsupport-hackathon-v0-bundle.zip"
        ).namelist()
    )
    for needed in ("competition.yaml", "logo.png", "scoring_t1/score.py", "scoring_t3/scoring/score_t3.py",
                   "reference_t4/track.txt", "pages/terms.md", "starting_kit/reefsupport-hackathon-starter.zip"):  # fmt: skip
        assert needed in names, needed


def test_score_program_requires_meta_and_reports_open_only(tmp_path):
    ref = {"reference.csv": REF_T1, "classes.json": CLASSES_T1}
    sub = {"submission_t1.csv": "image_id,point_id,pred_class\n1,p1,HC\n1,p2,SC\n1,p3,HC\n"}
    prog, inp = _stage_program(tmp_path / "a", "T1", ref, sub)
    assert _run(prog, inp, tmp_path / "oa").returncode == 0
    assert json.loads((tmp_path / "oa" / "scores.json").read_text())["open_only"] == 1
    full = {
        **sub,
        "submission_meta.json": '{"training_data": {"configs": ["c"], "flavour": "full"}}',
    }
    prog, inp = _stage_program(tmp_path / "b", "T1", ref, full)
    assert _run(prog, inp, tmp_path / "ob").returncode == 0
    assert json.loads((tmp_path / "ob" / "scores.json").read_text())["open_only"] == 0
    prog, inp = _stage_program(tmp_path / "c", "T1", ref, sub)
    (inp / "res" / "nested" / "submission_meta.json").unlink()
    r = _run(prog, inp, tmp_path / "oc")
    assert r.returncode == 1 and "submission_meta.json" in r.stderr


def test_build_reference_writes_labels_and_ignores_nothing_but_formats(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    sys.path.insert(0, str(CODABENCH))
    from build_reference import build

    src = tmp_path / "ref"
    src.mkdir()
    pts = [
        {"image_id": "t1h-00001", "point_idx": 0, "x": 50, "y": 20, "class_id": 0, "class_name": "HC"},
        {"image_id": "t1h-00001", "point_idx": 1, "x": 10, "y": 40, "class_id": -1, "class_name": "UNLABELLED"},
        {"image_id": "t1h-00001", "point_idx": 2, "x": 90, "y": 80, "class_id": 2, "class_name": "SC"},
    ]  # fmt: skip
    pq.write_table(pa.Table.from_pylist(pts), src / "points.parquet")
    meta = tmp_path / "metadata.parquet"
    pq.write_table(
        pa.Table.from_pylist([{"image_id": "t1h-00001", "width": 100, "height": 80}]), meta
    )
    classes = tmp_path / "t1_classes.json"
    classes.write_text(CLASSES_T1)
    train = tmp_path / "out" / "open" / "coral-points" / "data"
    train.mkdir(parents=True)
    pq.write_table(
        pa.Table.from_pylist([{"image_sha256": "aa"}, {"image_sha256": "bb"}]),
        train / "train-0.parquet",
    )
    pq.write_table(pa.Table.from_pylist([{"image_sha256": "zz"}]), train / "test-0.parquet")
    outs = [tmp_path / "r1", tmp_path / "r4"]
    info = build(src, classes, outs, meta, tmp_path / "tp.csv", tmp_path / "out")
    assert info == {"points": 3, "train_image_ids": 2}
    for d in outs:
        lines = (d / "reference.csv").read_text().splitlines()
        assert lines == ["image_id,point_id,x,y,label", "t1h-00001,0,50,20,HC",
                         "t1h-00001,1,10,40,-1", "t1h-00001,2,90,80,SC"]  # fmt: skip
        assert json.loads((d / "classes.json").read_text()) == json.loads(CLASSES_T1)
    assert (outs[1] / "train_image_ids.txt").read_text() == "aa\nbb\n"
    assert (tmp_path / "tp.csv").read_text().splitlines()[1] == "t1h-00001,0,0.500000,0.250000"

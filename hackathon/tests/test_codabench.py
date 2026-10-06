"""The Codabench scoring program (run exactly as the worker would) and the bundle builder."""

import json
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
REF_T1 = "image_id,point_id,x,y,label\n1,p1,0,0,a\n1,p2,0,0,b\n"


def test_score_program_t1(tmp_path):
    prog, inp = _stage_program(
        tmp_path, "T1", {"reference.csv": REF_T1, "classes.json": CLASSES},
        {"submission_t1.csv": "image_id,point_id,pred_class\n1,p1,a\n1,p2,a\n"},
    )  # fmt: skip
    r = _run(prog, inp, tmp_path / "out")
    assert r.returncode == 0, r.stderr
    scores = json.loads((tmp_path / "out" / "scores.json").read_text())
    assert scores["macro_f1"] == pytest.approx((2 / 3 + 0) / 2) and scores[
        "cover_mae"
    ] == pytest.approx(50.0)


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
    sel = "image_id,keep,point_id,relabel\n1,0,,\n2,1,p1,b\n"
    prog, inp = _stage_program(tmp_path / "t4", "T4",
                               {"reference.csv": REF_T1, "classes.json": CLASSES, "train_image_ids.txt": "1\n2\n"},
                               {"selection.csv": sel})  # fmt: skip
    assert _run(prog, inp, tmp_path / "o4").returncode == 0
    s = json.loads((tmp_path / "o4" / "scores.json").read_text())
    assert (s["valid"], s["n_dropped_images"], s["n_relabelled"]) == (1, 1, 1)


def test_score_program_rejects_bad_and_placeholder(tmp_path):
    prog, inp = _stage_program(tmp_path / "a", "T1", {"reference.csv": REF_T1, "classes.json": CLASSES},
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
    script = work / "codabench" / "make_bundle.sh"
    refused = subprocess.run(["bash", str(script)], capture_output=True, text=True)
    assert refused.returncode == 1 and "placeholder" in refused.stderr
    built = subprocess.run(
        ["bash", str(script), "--allow-placeholder"], capture_output=True, text=True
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
    ref = {"reference.csv": REF_T1, "classes.json": CLASSES}
    sub = {"submission_t1.csv": "image_id,point_id,pred_class\n1,p1,a\n1,p2,b\n"}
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

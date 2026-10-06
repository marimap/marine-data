from scoring.schemas import (
    is_open_only,
    validate_selection,
    validate_submission_meta,
    validate_t1_cover,
    validate_t1_submission,
    validate_t3_submission,
    with_meta,
    write_submission_meta,
)


def row(**kw):
    return {k: str(v) for k, v in kw.items()}


def test_t1_submission_validator():
    ok = [row(image_id="a", point_id="1", pred_class="x")]
    assert validate_t1_submission(ok, [("a", "1")], ["x", "y"]) == []
    assert "missing column" in validate_t1_submission([row(image_id="a")])[0]
    dup = ok + ok
    assert any("duplicate" in e for e in validate_t1_submission(dup))
    assert any("no prediction" in e for e in validate_t1_submission(ok, [("a", "1"), ("a", "2")]))
    assert any("not test points" in e for e in validate_t1_submission(ok, [("b", "1")]))


def test_t1_cover_validator():
    assert validate_t1_cover([row(image_id="a", x=0.4, y=0.6)], ["x", "y"]) == []
    assert any(
        "more than 1" in e for e in validate_t1_cover([row(image_id="a", x=0.7, y=0.6)], ["x", "y"])
    )
    assert any(
        "[0, 1]" in e for e in validate_t1_cover([row(image_id="a", x=-1, y=0.6)], ["x", "y"])
    )
    assert "missing column" in validate_t1_cover([row(image_id="a", x=0.1)], ["x", "y"])[0]


def test_t3_validator_rejects_nan_and_bad_scores():
    base = dict(image_id="a", label="x", score=0.5, x_min=0, y_min=0, x_max=5, y_max=5)
    assert validate_t3_submission([row(**base)], ["a"], ["x"]) == []
    assert validate_t3_submission([row(**{**base, "score": "nan"})])
    assert validate_t3_submission([row(**{**base, "y_max": 0})])


def test_selection_validator():
    ids, classes = {"a", "b"}, ["x", "y"]
    pts = [("a", "0"), ("a", "1")]
    good = [
        row(image_id="a", keep=1, point_id=0, relabel="y"),
        row(image_id="b", keep=0, point_id="", relabel=""),
    ]
    assert validate_selection(good, ids, classes, pts) == []
    bad = [
        row(image_id="zz", keep=1, point_id="", relabel=""),  # not in train
        row(image_id="a", keep=2, point_id="", relabel=""),  # bad keep
        row(image_id="a", keep=1, point_id="", relabel="x"),  # relabel without point
        row(image_id="a", keep=1, point_id="1", relabel="nope"),  # unknown class
        row(image_id="a", keep=1, point_id="9", relabel=""),  # unknown point
        row(image_id="a", keep=1, point_id="9", relabel=""),  # duplicate
    ]
    errs = " | ".join(validate_selection(bad, ids, classes, pts))
    for needle in ("not in the training split", "keep must be", "needs a point_id", "unknown class",
                   "is not in the training split", "duplicate"):  # fmt: skip
        assert needle in errs


def test_submission_meta_validator_and_open_only(tmp_path):
    ok = {"training_data": {"configs": ["coral-points"], "flavour": "open"}}
    assert validate_submission_meta(ok) == []
    assert is_open_only(ok) and not is_open_only(
        {"training_data": {"configs": ["x"], "flavour": "full"}}
    )
    assert validate_submission_meta({}) and validate_submission_meta({"training_data": []})
    assert any(
        "configs" in e
        for e in validate_submission_meta({"training_data": {"configs": [], "flavour": "open"}})
    )
    assert any(
        "flavour" in e
        for e in validate_submission_meta({"training_data": {"configs": ["a"], "flavour": "nc"}})
    )
    path = write_submission_meta(tmp_path, ["coral-points", "seagrass"], "full", team="t")
    assert with_meta({"macro_f1": 1.0}, path) == {"macro_f1": 1.0, "open_only": 0}
    assert with_meta({"macro_f1": 1.0}, None) == {"macro_f1": 1.0}

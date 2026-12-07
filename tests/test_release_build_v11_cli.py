"""``release build --v11``: the split-map refusal and the ``--allow-unsplit`` plumbing (PR-B2)."""

from __future__ import annotations

from pathlib import Path

import pytest

import marinedata.cli_release as cli_release
from marinedata.cli import main
from marinedata.release_lock import unlocked_for_tests
from marinedata.splitmap import SplitMap, save_split_map
from marinedata.task_layers.v11_tables import UnsplitImagesError, require_v1_tree


def _argv(tmp_path: Path, *extra: str) -> list[str]:
    argv = ["release", "build", "--release", "t1", "--split-map", str(tmp_path / "SPLIT_MAP.json")]
    return [*argv, "--out", str(tmp_path / "out"), "--flavour", "open", "--tasks", "v2", *extra]


def test_v11_refuses_generate_split_map_and_names_the_release_split_map_path(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(_argv(tmp_path, "--v11", "--generate-split-map", "--no-near-dup")) == 1
    err = capsys.readouterr().err
    assert "release split-map --inherit <PRIOR_SPLIT_MAP> --lock <lock>" in err
    assert "--out <SPLIT_MAP_FILE>" in err
    assert not (tmp_path / "SPLIT_MAP.json").exists() and not (tmp_path / "out").exists()


def test_allow_unsplit_needs_v11(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(_argv(tmp_path, "--allow-unsplit")) == 1
    assert "--allow-unsplit needs --v11" in capsys.readouterr().err


@pytest.mark.parametrize("allow", [False, True])
def test_allow_unsplit_reaches_build_release_and_the_refusal_is_reported(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    allow: bool,
) -> None:
    ratios = {"train": 0.70, "val": 0.15, "test": 0.15}
    now = "2026-10-15T00:00:00+00:00"
    save_split_map(
        tmp_path / "SPLIT_MAP.json",
        SplitMap(
            by="group", seed=0, ratios=ratios, assignments={"g": "train"}, generated_at=now,
            release="t1", stratify="source",
        ),
    )  # fmt: skip
    seen: list[tuple[bool, bool]] = []

    def fake_build(registry, **kwargs):  # type: ignore[no-untyped-def]
        seen.append((kwargs["v11"], kwargs["allow_unsplit"]))
        raise UnsplitImagesError("2 admitted image(s) have no split in the split map")

    monkeypatch.setattr(cli_release, "build_release", fake_build)
    extra = [
        "--v11",
        "--allow-null-quality",
        "--local-only",
        *(["--allow-unsplit"] if allow else []),
    ]
    with unlocked_for_tests():
        assert main(_argv(tmp_path, *extra)) == 1
    assert seen == [(True, allow)]
    assert "release build: 2 admitted image(s) have no split" in capsys.readouterr().err


def test_v1_dir_needs_v11(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(_argv(tmp_path, "--v1-dir", str(tmp_path))) == 1
    assert "--v1-dir needs --v11" in capsys.readouterr().err


@pytest.mark.parametrize("given", [False, True])
def test_v1_dir_reaches_build_release_and_a_missing_v1_tree_is_reported(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    given: bool,
) -> None:
    now = "2026-10-15T00:00:00+00:00"
    ratios = {"train": 0.70, "val": 0.15, "test": 0.15}
    save_split_map(
        tmp_path / "SPLIT_MAP.json",
        SplitMap(
            by="group", seed=0, ratios=ratios, assignments={"g": "train"}, generated_at=now,
            release="t1", stratify="source",
        ),
    )  # fmt: skip
    seen: list[object] = []

    def fake_build(registry, **kwargs):  # type: ignore[no-untyped-def]
        seen.append(kwargs["v1_dir"])
        require_v1_tree(["coralscapes"])  # what build_release does for a lock with a v1.0 source

    monkeypatch.setattr(cli_release, "build_release", fake_build)
    v1 = str(tmp_path / "v1")
    extra = ["--v11", "--allow-null-quality", "--local-only", *(["--v1-dir", v1] if given else [])]
    with unlocked_for_tests():
        assert main(_argv(tmp_path, *extra)) == 1
    assert seen == [v1 if given else None]
    err = capsys.readouterr().err
    assert "release build: the lock admits v1.0 source(s) coralscapes" in err
    assert "--v1-dir DIR" in err


def _v11_argv(tmp_path: Path, *extra: str) -> list[str]:
    return _argv(tmp_path, "--v11", "--local-only", *extra)


def _split_map(tmp_path: Path) -> None:
    save_split_map(
        tmp_path / "SPLIT_MAP.json",
        SplitMap(
            by="group", seed=0, ratios={"train": 0.70, "val": 0.15, "test": 0.15},
            assignments={"g": "train"}, generated_at="2026-10-15T00:00:00+00:00",
            release="t1", stratify="source",
        ),
    )  # fmt: skip


def test_v11_build_requires_quality_and_meow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _split_map(tmp_path)
    monkeypatch.setattr(
        cli_release, "build_release", lambda *a, **k: pytest.fail("the build must not start")
    )
    assert main(_v11_argv(tmp_path)) == 1
    err = capsys.readouterr().err
    assert "--quality" in err and "--meow" in err and "--allow-null-quality" in err
    assert main(_v11_argv(tmp_path, "--quality", "q.parquet")) == 1  # --meow still missing
    assert "--meow" in capsys.readouterr().err
    assert main(_argv(tmp_path, "--quality", "q.parquet")) == 1  # the flags need --v11
    assert "need --v11" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("allow", [False, True])
def test_allow_null_quality_recorded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, allow: bool
) -> None:
    _split_map(tmp_path)
    seen: list[dict] = []

    def fake_build(registry, **kwargs):  # type: ignore[no-untyped-def]
        seen.append(
            {k: kwargs[k] for k in ("quality", "meow", "metadata_dir", "allow_null_quality")}
        )
        raise UnsplitImagesError("stop here")

    monkeypatch.setattr(cli_release, "build_release", fake_build)
    extra = ["--allow-null-quality"] if allow else ["--quality", "q.parquet", "--meow", "m.geojson"]
    with unlocked_for_tests():
        assert main(_v11_argv(tmp_path, *extra)) == 1
    want = (
        {"quality": None, "meow": None} if allow else {"quality": "q.parquet", "meow": "m.geojson"}
    )
    assert seen == [{**want, "metadata_dir": None, "allow_null_quality": allow}]


def test_allow_null_quality_lands_in_v11_tables_json(tmp_path: Path) -> None:
    import json

    from marinedata.task_layers.v11_tables import inputs_from_build, write_v11_report

    inputs = inputs_from_build(
        taxonomy_version="3.0.0", roots={}, manifests=[], v1_config_shas={},
        split_map=type("M", (), {"assignments": {}, "withheld": ()})(), allow_null_quality=True,
    )  # fmt: skip
    path = write_v11_report({}, tmp_path, metadata_inputs=inputs.metadata_inputs)
    recorded = json.loads(path.read_text())["metadata_inputs"]
    assert recorded == {
        "quality": None,
        "meow": None,
        "metadata_dir": None,
        "allow_null_quality": True,
    }

"""scripts/pool_check_plan_copy.sh and the build script's plan copy (r27)."""

from __future__ import annotations

import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHECK = ROOT / "scripts" / "pool_check_plan_copy.sh"
REGISTRY = ROOT / "registry" / "pool-plans" / "plan-c.yaml"


def _run(out: Path) -> int:
    return subprocess.run([str(CHECK), str(out), str(REGISTRY)], capture_output=True).returncode


def test_missing_copy_fails(tmp_path: Path) -> None:
    assert _run(tmp_path) == 1


def test_differing_copy_fails(tmp_path: Path) -> None:
    (tmp_path / "plan.yaml").write_text(REGISTRY.read_text() + "# drift\n")
    assert _run(tmp_path) == 1


def test_identical_copy_passes(tmp_path: Path) -> None:
    (tmp_path / "plan.yaml").write_bytes(REGISTRY.read_bytes())
    assert _run(tmp_path) == 0


def test_build_script_copies_plan_before_release_build() -> None:
    text = (ROOT / "scripts" / "pool_build_c.sh").read_text()
    copy = text.index('registry/pool-plans/plan-c.yaml" "$OUT/plan.yaml"')
    assert copy < text.index('log "release build"')
    assert "pool_check_plan_copy.sh" in text

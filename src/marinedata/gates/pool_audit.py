"""P5 read side: an ingested audit counts only while its stored sheet hashes the same."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from pathlib import Path
from typing import Any

AUDITS_DIR = (
    "audits"  # <pool dir>/audits/<source>.tsv = the canonical sheet `curate audit-ingest` stored
)


def sheet_path(pool_dir: Path, source: str) -> Path:
    return pool_dir / AUDITS_DIR / f"{source}.tsv"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sheet_hashes(pool_dir: Path, audits: Mapping[str, Any]) -> dict[str, str]:
    """Current sha256 of each audited source's stored sheet; a missing sheet has no entry."""
    return {
        s: sha256_file(sheet_path(pool_dir, s)) for s in audits if sheet_path(pool_dir, s).is_file()
    }


def audit_failure(audit: object, actual_sha: str | None) -> str | None:
    """Why this audit does not satisfy P5, or None when it does."""
    if not isinstance(audit, Mapping):
        return "failed: not an ingested audit record (run `curate audit-ingest`)"
    if audit.get("verdict") != "PASS":
        return f"failed: {audit.get('reason') or audit.get('verdict')}"
    if actual_sha is None:
        return "failed: stored sheet is missing"
    if actual_sha != audit.get("sheet_sha256"):
        return "failed: sheet sha256 does not match the ingested record (tampered or replaced)"
    return None

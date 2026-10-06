"""Read a class file (``t1_classes.json`` / ``t3_classes.json``) without hard-coding any class.

Accepted shapes: a list, or ``{"classes": [...]}``; each entry is a string or a dict with ``name``
(else ``id``) and optionally ``taxa`` / ``taxon_node_ids`` / ``members`` (taxon node ids mapped to
that class). A top-level ``taxon_to_class`` / ``mapping`` dict is also honoured.
"""

from __future__ import annotations

import json
from pathlib import Path

_TAXA_KEYS = ("taxa", "taxon_node_ids", "taxon_ids", "members")


def read_class_spec(path: str | Path) -> tuple[list[str], dict[str, str]]:
    """Return (class names in file order, taxon_node_id -> class name)."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    entries = data.get("classes", []) if isinstance(data, dict) else data
    names: list[str] = []
    mapping: dict[str, str] = {}
    for e in entries:
        if isinstance(e, str):
            names.append(e)
            continue
        name = str(e.get("name") or e.get("id"))
        names.append(name)
        for key in _TAXA_KEYS:
            for taxon in e.get(key, []) or []:
                mapping[str(taxon)] = name
    if isinstance(data, dict):
        for key in ("taxon_to_class", "mapping"):
            mapping.update({str(k): str(v) for k, v in (data.get(key) or {}).items()})
    if not names or len(set(names)) != len(names):
        raise ValueError(f"{path}: need a non-empty list of unique class names")
    return names, mapping


def read_class_names(path: str | Path) -> list[str]:
    return read_class_spec(path)[0]

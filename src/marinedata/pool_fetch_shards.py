"""Shard bookkeeping for ``pool fetch`` kind ``tar_stream`` (r14): NCRMP on Hugging Face.

The fetch rows carry no shard url (the metadata table has none), only the member name. The shard
list comes from the source's ingest spec (``params.repo`` / ``version`` / ``include``), read from
the Hub tree API through the harvest-guarded ``open_url``. A shard that was streamed to its end is
recorded in ``fetch-shards-<source>.json`` so a re-run skips it.
"""

from __future__ import annotations

import fnmatch
import json
import os
import urllib.parse
from collections.abc import Callable
from pathlib import Path
from typing import Any

HF_HOST = "huggingface.co"
ShardResolver = Callable[[str, Any], list[str]]  # (source, CountingHttp) -> shard urls


def hf_shard_urls(repo: str, version: str, include: list[str], http: Any) -> list[str]:
    """Sorted ``resolve`` urls of the repo files matching any ``include`` glob."""
    tree = f"https://{HF_HOST}/api/datasets/{repo}/tree/{urllib.parse.quote(version, safe='')}"
    with http.open_url(tree) as resp:
        entries = json.loads(resp.read())
    names = sorted(
        e["path"]
        for e in entries
        if e.get("type", "file") == "file" and any(fnmatch.fnmatch(e["path"], g) for g in include)
    )
    base = f"https://{HF_HOST}/datasets/{repo}/resolve/{urllib.parse.quote(version, safe='')}"
    return [f"{base}/{urllib.parse.quote(n)}" for n in names]


class ShardState:
    """Which shards of one source were streamed to the end (resume)."""

    def __init__(self, out: Path, source: str) -> None:
        self.path = out / f"fetch-shards-{source}.json"
        self.done: set[str] = set()
        if self.path.is_file():
            self.done = set(json.loads(self.path.read_text()).get("done", []))

    def mark(self, url: str) -> None:
        self.done = self.done | {url}
        tmp = self.path.with_name(self.path.name + ".part")
        tmp.write_text(json.dumps({"done": sorted(self.done)}) + "\n")
        os.replace(tmp, self.path)

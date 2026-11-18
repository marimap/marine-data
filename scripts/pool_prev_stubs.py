"""Replace the shard files of a published pool release by stubs (the Hub holds the bytes).

``stub DIR``  verify every local shard against the lock and the Hub LFS sha256 at the release tag,
              list mismatches (exit 1, nothing written) or write the stubs + PREV_SHARDS.json;
``drop DIR``  delete the data shards (only the ``data/<config>/*.parquet`` files) after re-checking
              the stubs against the lock; prints the bytes freed.
Run with ``python -I``; reads the Hub (metadata only), writes nothing there.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

CONFIG = "pretrain-pool"


def _info(folder: Path) -> tuple[str, str, dict[str, str]]:
    from marinedata.release_publish import tag_for

    release = json.loads((folder / "RELEASE.json").read_text())
    lock = yaml.safe_load((folder / "release.lock.yaml").read_text())
    return release["repo_id"], tag_for(release["release"]), dict(lock["shards"])


def cmd_stub(folder: Path) -> int:
    from marinedata.pool_prev_shards import PrevShardsError, sha256_file, verify_hub, write_stubs

    repo, tag, pinned = _info(folder)
    local = {p.name: p for p in sorted((folder / "data" / CONFIG).glob("*.parquet"))}
    mismatches = [n for n in sorted(pinned) if n not in local or sha256_file(local[n]) != pinned[n]]
    try:
        verify_hub(repo, tag, CONFIG, pinned)
    except PrevShardsError as exc:
        mismatches.append(f"hub: {exc}")
    print(
        json.dumps(
            {
                "dir": str(folder),
                "repo": repo,
                "tag": tag,
                "shards": len(pinned),
                "mismatches": mismatches,
            }
        )
    )
    if mismatches:
        return 1
    write_stubs(folder, CONFIG, repo, tag, pinned, lambda *_a: None)  # Hub already verified above
    return 0


def cmd_drop(folder: Path) -> int:
    from marinedata.pool_prev_shards import entries, sha256_file

    _repo, _tag, pinned = _info(folder)
    pins = entries(folder)
    if set(pins) != set(pinned) or any(pins[n]["sha256"] != pinned[n] for n in pinned):
        print("stubs do not match the lock: run `stub` first", file=sys.stderr)
        return 1
    for n, pin in pins.items():
        if sha256_file(folder / "meta" / CONFIG / n) != pin["stub_sha256"]:
            print(f"stub {n} does not hash to its pin", file=sys.stderr)
            return 1
    freed = 0
    for p in sorted((folder / "data" / CONFIG).glob("*.parquet")):
        if p.name in pinned:
            freed += p.stat().st_size
            p.unlink()
    print(json.dumps({"dir": str(folder), "deleted_bytes": freed}))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cmd", choices=("stub", "drop"))
    ap.add_argument("dir", type=Path)
    a = ap.parse_args(argv)
    return {"stub": cmd_stub, "drop": cmd_drop}[a.cmd](a.dir)


if __name__ == "__main__":
    sys.exit(main())

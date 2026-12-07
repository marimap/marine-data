"""``release publish`` of a pretrain-pool release (RELEASE.json ``kind: pool``): additive.

A pool adds ONE config to a live repo, so it never uses the full-release parts (those rewrite
``provenance/*`` and upload the whole card). Here the plan is a list of operations against the
Hub repo as it is now, and :func:`assert_additive` refuses it unless every operation is

* an ``add`` under ``data/pretrain-pool/`` or ``provenance/pretrain-pool/``, or
* the ``modify`` of ``README.md`` (merged from the CURRENT Hub README, see
  :mod:`marinedata.pool_card_merge`; the version and config-count statements are updated by
  :mod:`marinedata.pool_card_fixup`), or
* the ``modify`` of the root ``croissant.json`` (the pool record is merged into the CURRENT Hub
  record, additions only, checked by :func:`marinedata.pool_card_fixup.croissant_is_additive`).

A delete, a modify of any other file, or an add elsewhere stops the publish. When the config is
already on the Hub the publish runs in EXTEND mode (:mod:`marinedata.release_publish_extend`):
new data shards and ``data/sources/*.parquet`` are adds, ``provenance/<config>/`` files may be
modified, a data file already on the Hub is kept only if its sha256 matches (never re-uploaded). The
pool's own record is also added as ``provenance/pretrain-pool/croissant.json``. ``--go`` makes
ONE commit pinned to the parent sha it read (a moved main fails the commit), then tags that
commit. The gates are the same fail-closed set as for a full release
(:func:`marinedata.gates.publish_verdict`: REQUIRED + FAIL_CLOSED + the file's own list)."""

from __future__ import annotations

import difflib
import json
import os
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import yaml

from .pool_card_fixup import croissant_is_additive, dump, merge_croissant, update_card_version
from .pool_card_merge import CONFIG_ID, CardMergeError, merge_card, version_row
from .pool_card_totals import bump_croissant, new_source_count, update_card_totals
from .pool_lock import pool_lock_problems
from .pool_prev_shards import entries as stub_entries
from .release_lock import LOCK_FILE
from .release_provenance import _scrub
from .release_publish_extend import assert_extend, hub_data_sha256, is_extend, keep_identical

DATA_PREFIX = f"data/{CONFIG_ID}/"
PROVENANCE_PREFIX = f"provenance/{CONFIG_ID}/"
SOURCES_PREFIX = "data/sources/"
README = "README.md"
ROOT_CROISSANT = "croissant.json"
PROVENANCE_FILES = (
    "GATES.json",
    LOCK_FILE,
    "croissant.json",
    "ATTRIBUTION.parquet",
    "ATTRIBUTION.md",
)
PUBLIC_KEYS = ("release", "kind", "flavour", "repo_id", "lock_sha256", "configs", "takedown_url")
STATE_FILE = "PUBLISH_STATE.json"


class PoolPublishRefused(Exception):
    def __init__(self, problems: list[str]) -> None:
        super().__init__("; ".join(problems))
        self.problems = list(problems)


@dataclass(frozen=True)
class Op:
    path: str
    kind: str  # add | modify | delete
    nbytes: int
    source: Path | None = None
    content: bytes | None = None


def is_pool_release(release_dir: Path) -> bool:
    try:
        return json.loads((Path(release_dir) / "RELEASE.json").read_text()).get("kind") == "pool"
    except (OSError, ValueError, AttributeError):
        return False


def assert_additive(ops: list[Op]) -> None:
    """Raise unless every op is an add under the pool paths or a modify of README/root croissant."""
    bad = []
    for op in ops:
        if op.kind == "delete":
            bad.append(f"{op.path}: delete")
        elif op.path in (README, ROOT_CROISSANT):
            if op.kind != "modify":
                bad.append(f"{op.path}: {op.kind} (merged into the Hub one)")
        elif op.kind != "add":
            bad.append(f"{op.path}: {op.kind} (an existing Hub file would change)")
        elif not op.path.startswith((DATA_PREFIX, PROVENANCE_PREFIX)):
            bad.append(f"{op.path}: add outside {DATA_PREFIX} and {PROVENANCE_PREFIX}")
    if bad:
        raise PoolPublishRefused([f"not additive: {line}" for line in bad])


def _refuse(problems: list[str]) -> None:
    raise PoolPublishRefused(problems)


def public_release(release: dict, lock: dict) -> dict:
    """RELEASE.json for the Hub: build facts and the sources in the lock; no paths, no evidence."""
    out = {k: release[k] for k in PUBLIC_KEYS if k in release}
    out["sources"] = lock.get("sources", [])
    return _scrub(out)


def plan_ops(
    folder: Path,
    release_dir: Path,
    hub_files: set[str],
    readme: str,
    croissant: str | None = None,
    hub_sha: Mapping[str, str] | None = None,
) -> list[Op]:
    """Every operation of the publish, classified against the files the Hub has now."""
    release = json.loads((release_dir / "RELEASE.json").read_text())
    lock = yaml.safe_load((release_dir / LOCK_FILE).read_text())
    files: list[tuple[str, Path | None, bytes | None]] = [
        (f"{DATA_PREFIX}{p.name}", p, None)
        for p in sorted((folder / "data" / CONFIG_ID).glob("*.parquet"))
    ]
    public = json.dumps(public_release(release, lock), indent=2, sort_keys=True) + "\n"
    stubbed = stub_entries(folder)
    files.append((f"{PROVENANCE_PREFIX}RELEASE.json", None, public.encode()))
    for name in PROVENANCE_FILES:
        src = (release_dir if name == LOCK_FILE else folder) / name
        if not src.is_file():
            raise PoolPublishRefused([f"{src} is missing: run the gates / croissant first"])
        files.append((f"{PROVENANCE_PREFIX}{name}", src, None))
    if hub_sha is not None:  # extend mode: the new rows of other tables (data/sources/*.parquet)
        files += [
            (f"{SOURCES_PREFIX}{p.name}", p, None)
            for p in sorted((folder / "data" / "sources").glob("*.parquet"))
        ]
    files.append((README, None, readme.encode()))
    if croissant is not None:
        files.append((ROOT_CROISSANT, None, croissant.encode()))
    ops = []
    for name, pin in sorted(stubbed.items()):  # held as stubs: the Hub has the bytes
        path = f"{DATA_PREFIX}{name}"
        same = hub_sha is not None and hub_sha.get(path) == pin["sha256"]
        ops.append(Op(path, "keep" if same else "modify", int(pin["bytes"])))
    for path, src, content in files:
        size = src.stat().st_size if src else len(content or b"")
        kind = "modify" if path in hub_files else "add"
        if hub_sha is not None and path.startswith(DATA_PREFIX) and src is not None:
            kind = keep_identical(path, src, kind, hub_sha)
        ops.append(Op(path, kind, size, src, content))
    return sorted(ops, key=lambda o: o.path)


def render_tsv(ops: list[Op]) -> str:
    return "path\top\tbytes\n" + "".join(f"{o.path}\t{o.kind}\t{o.nbytes}\n" for o in ops)


def readme_diff(old: str, new: str) -> str:
    return "".join(
        difflib.unified_diff(
            old.splitlines(keepends=True),
            new.splitlines(keepends=True),
            "Hub README.md",
            "merged README.md",
        )
    )


def merged_readme(
    hub_readme: str, folder: Path, release_dir: Path, tag: str, gates: tuple[str, ...] = ()
) -> str:
    release = json.loads((release_dir / "RELEASE.json").read_text())
    rows = release["configs"][CONFIG_ID]["train"]
    date = datetime.now(UTC).date().isoformat()
    row = version_row(tag, date, rows, len(release["lock_sources"]))
    section = (folder / "CARD_SECTION.md").read_text()
    try:
        merged = merge_card(hub_readme, (folder / README).read_text(), section, row)
        merged = update_card_version(merged, tag, date)
        return update_card_totals(merged, section, tag, date, rows, sorted(gates))
    except CardMergeError as exc:
        raise PoolPublishRefused([f"card merge: {exc}"]) from exc


def merged_croissant(
    hub_croissant: str, folder: Path, hub_readme: str, tag: str, date: str | None = None
) -> str:
    """The Hub root croissant.json with the pool record merged in and its version, date and counts
    bumped; refuses a non-additive result."""
    root = json.loads(hub_croissant)
    date = date or datetime.now(UTC).date().isoformat()
    try:
        merged = merge_croissant(root, json.loads((folder / "croissant.json").read_text()))
        section = (folder / "CARD_SECTION.md").read_text()
        merged = bump_croissant(merged, tag, date, new_source_count(hub_readme, section))
    except CardMergeError as exc:
        raise PoolPublishRefused([f"croissant merge: {exc}"]) from exc
    problems = croissant_is_additive(root, merged)
    if problems:
        raise PoolPublishRefused([f"croissant merge not additive: {p}" for p in problems])
    return dump(merged)


def lock_problems(release_dir: Path, folder: Path) -> list[str]:
    from .release_lock import lock_sha256

    release = json.loads((release_dir / "RELEASE.json").read_text())
    lock = release_dir / LOCK_FILE
    if not lock.is_file():
        return [f"{lock} missing"]
    if lock_sha256(lock) != release.get("lock_sha256"):
        return [f"{lock} does not hash to the lock_sha256 in RELEASE.json"]
    return pool_lock_problems(lock, folder)


def _token_present() -> bool:
    if os.environ.get("HF_TOKEN"):
        return True
    from huggingface_hub import get_token

    return bool(get_token())


def run(args) -> int:
    """``release publish`` of a pool release; dry run unless ``--go``."""
    from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download

    from .flavours import flavour_spec
    from .gates import publish_verdict
    from .release_publish import tag_for

    folder = args.folder or args.out / "releases" / args.release_id / CONFIG_ID
    release_dir = args.release_dir or folder
    tag = tag_for(args.release_id)
    repo = flavour_spec(args.flavour).repo_id
    try:
        if args.part or args.v1_dir:
            raise PoolPublishRefused(["a pool release has no --part and no --v1-dir"])
        release = json.loads((release_dir / "RELEASE.json").read_text())
        problems = []
        if release.get("release") != args.release_id:
            problems.append(
                f"RELEASE.json is release {release.get('release')!r}, not {args.release_id!r}"
            )
        if release.get("flavour") != args.flavour or release.get("repo_id") != repo:
            problems.append(f"RELEASE.json is not flavour {args.flavour} / {repo}")
        problems += lock_problems(release_dir, folder)
        required, gate_issues = publish_verdict(folder)
        if problems + gate_issues:
            raise PoolPublishRefused(problems + gate_issues)
        api = HfApi()
        info = api.repo_info(repo, repo_type="dataset")
        parent = info.sha
        hub_files = set(api.list_repo_files(repo, repo_type="dataset", revision=parent))
        hub_readme = Path(
            hf_hub_download(repo, README, repo_type="dataset", revision=parent)
        ).read_text()
        extend = is_extend(hub_files)
        hub_sha = None
        if extend:
            local = [
                f"{DATA_PREFIX}{p.name}" for p in (folder / "data" / CONFIG_ID).glob("*.parquet")
            ] + [f"{DATA_PREFIX}{n}" for n in stub_entries(folder)]
            on_hub = [f for f in local if f in hub_files]
            hub_sha = hub_data_sha256(api, repo, parent, on_hub) if on_hub else {}
        hub_croissant = Path(
            hf_hub_download(repo, ROOT_CROISSANT, repo_type="dataset", revision=parent)
        ).read_text()
        if extend:
            from .release_publish_pool_extend import extend_croissant_text, extend_readme

            try:
                readme = extend_readme(hub_readme, folder, release_dir, tag, required)
                croissant = extend_croissant_text(hub_croissant, folder, hub_readme, tag)
            except CardMergeError as exc:
                raise PoolPublishRefused([f"extend refresh: {exc}"]) from exc
        else:
            readme = merged_readme(hub_readme, folder, release_dir, tag, required)
            croissant = merged_croissant(hub_croissant, folder, hub_readme, tag)
        ops = plan_ops(folder, release_dir, hub_files, readme, croissant, hub_sha)
        if extend:
            assert_extend(ops, _refuse)
        else:
            assert_additive(ops)
        if tag in {r.name for r in api.list_repo_refs(repo, repo_type="dataset").tags}:
            raise PoolPublishRefused([f"tag {tag} already exists on {repo}"])
    except (PoolPublishRefused, OSError, ValueError) as exc:
        for line in getattr(exc, "problems", [str(exc)]):
            print(f"release publish: refused: {line}", file=sys.stderr)
        return 1
    if getattr(args, "ops_out", None):
        Path(args.ops_out).write_text(render_tsv(ops))
    if getattr(args, "readme_diff_out", None):
        Path(args.readme_diff_out).write_text(readme_diff(hub_readme, readme))
    kept = [o for o in ops if o.kind == "keep"]
    ops = [o for o in ops if o.kind != "keep"] if args.go else ops
    adds = [o for o in ops if o.kind == "add"]
    print(
        f"release publish (pool): {'UPLOAD (--go)' if args.go else 'DRY RUN (add --go to upload)'}"
    )
    print(f"  repo {repo}, parent {parent}, tag {tag}, gates {len(required)} required, all passed")
    print(
        f"  adds {len(adds)} ({sum(o.nbytes for o in adds):,} bytes), "
        f"modifies {len(ops) - len(adds) - len(kept)}, kept (identical on the Hub) {len(kept)}"
    )
    if not args.go:
        return 0
    if not _token_present():
        print("release publish: refused: no Hugging Face login or HF_TOKEN", file=sys.stderr)
        return 1
    operations = [
        CommitOperationAdd(o.path, o.content if o.source is None else str(o.source))
        for o in ops
        if o.kind != "keep"
    ]
    try:
        commit = api.create_commit(
            repo, operations, repo_type="dataset", parent_commit=parent,
            commit_message=f"{'Extend' if extend else 'Add'} {CONFIG_ID} config ({tag})",
        )  # fmt: skip
        sha = commit.oid
        api.create_tag(
            repo, tag=tag, revision=sha, repo_type="dataset", exist_ok=False,
            tag_message=f"marinedata release {args.release_id} ({args.flavour}), "
            f"lock {release['lock_sha256']}",
        )  # fmt: skip
    except Exception as exc:  # Hub errors: say which, never echo a token
        print(f"release publish: upload failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    state = {
        "repo_id": repo,
        "release": args.release_id,
        "parent": parent,
        "commit": sha,
        "tag": tag,
    }
    (release_dir / STATE_FILE).write_text(json.dumps(state, indent=1, sort_keys=True) + "\n")
    print(f"release publish: {repo}: commit {sha} (parent {parent}), tagged {tag}")
    return 0

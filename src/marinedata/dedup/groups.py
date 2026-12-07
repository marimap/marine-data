"""Grouping (``dup_cluster_id``, ``split_group_id``) and the split-leak gate.

``dup_cluster_id`` is the connected component of confirmed duplicate pairs over unique
``sha256``. ``split_group_id`` additionally unions every declared group key a record
carries — ``sg:<source>/<split_group>`` (video / sequence / dive / campaign as each
registry rule defines it), ``seq:``, ``stereo:``, ``parent:`` (patch -> parent) — so a
split can be assigned per group without leaking. Upstream split membership is carried,
not unioned (unioning "all upstream test images" into one group would be meaningless):
``upstream_splits`` lists every upstream split seen in the group, and the gate refuses a
group holding an upstream-``test`` member anywhere in our ``train``.

Ids are content-derived and stable across runs: ``dc-``/``sg-`` + the first 16 hex of
the smallest member sha256.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path


class UnionFind:
    def __init__(self) -> None:
        self.parent: dict[str, str] = {}

    def find(self, x: str) -> str:
        parent = self.parent
        parent.setdefault(x, x)
        root = x
        while parent[root] != root:
            root = parent[root]
        while parent[x] != root:
            parent[x], x = root, parent[x]
        return root

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if rb < ra:
                ra, rb = rb, ra
            self.parent[rb] = ra


def dup_clusters(shas: Iterable[str], pairs: Iterable[tuple[str, str]]) -> dict[str, str]:
    """``sha256 -> dup_cluster_id`` for every sha (singletons get their own id)."""
    uf = UnionFind()
    for sha in shas:
        uf.find(sha)
    for a, b in pairs:
        uf.union(a, b)
    members: dict[str, list[str]] = defaultdict(list)
    for sha in list(uf.parent):
        members[uf.find(sha)].append(sha)
    return {s: "dc-" + min(ms)[:16] for ms in members.values() for s in ms}


@dataclass(frozen=True)
class GroupRecord:
    record_id: str
    sha256: str
    keys: Sequence[str] = ()
    upstream_split: str | None = None


def split_groups(
    records: Sequence[GroupRecord], clusters: dict[str, str]
) -> tuple[dict[str, str], dict[str, list[str]]]:
    """``(sha256 -> split_group_id, split_group_id -> sorted upstream splits)``."""
    uf = UnionFind()
    for rec in records:
        node = "img:" + rec.sha256
        uf.union(node, "dc:" + clusters.get(rec.sha256, rec.sha256))
        for key in rec.keys:
            uf.union(node, "key:" + key)
    members: dict[str, list[str]] = defaultdict(list)
    for rec in records:
        members[uf.find("img:" + rec.sha256)].append(rec.sha256)
    gid_of_root = {root: "sg-" + min(shas)[:16] for root, shas in members.items()}
    sha_to_group = {rec.sha256: gid_of_root[uf.find("img:" + rec.sha256)] for rec in records}
    upstream: dict[str, set[str]] = defaultdict(set)
    for rec in records:
        if rec.upstream_split:
            upstream[sha_to_group[rec.sha256]].add(rec.upstream_split)
    return sha_to_group, {g: sorted(s) for g, s in upstream.items()}


# --------------------------------------------------------------------------- pool bridge


_SESSION_PREFIXES = ("session:", "seatizen-session/")
_PLATFORM_INDEX = re.compile(r"-\d+$")


def normalise_group_key(key: str) -> str:
    """The one held-out key normaliser: casefold, and for session keys drop the trailing platform
    index (``kite`` and ``KITE-01`` are the same session). Used by curate select, the pool gate
    and pool export; never re-implement it."""
    k = str(key).strip().casefold()
    if k.startswith(_SESSION_PREFIXES):
        k = _PLATFORM_INDEX.sub("", k)
    return k


def pool_keys(
    source_id: str | None = None,
    *,
    site_id: str | None = None,
    survey_id: str | None = None,
    doi: str | None = None,
    sequence_id: str | None = None,
) -> list[str]:
    """Group keys of a pool row: ``site:<source>/<site>``, ``survey:<id>``, ``doi:<doi>`` and
    ``seq:<source>/<sequence>`` (ROADMAP C.7.5). A key whose parts are missing is omitted."""
    keys: list[str] = []
    if source_id and site_id:
        keys.append(f"site:{source_id}/{site_id}")
    if survey_id:
        keys.append(f"survey:{survey_id}")
    if doi:
        keys.append(f"doi:{doi.strip().lower()}")
    if source_id and sequence_id:
        keys.append(f"seq:{source_id}/{sequence_id}")
    return sorted(keys)


@dataclass(frozen=True)
class PoolGrouping:
    """Result of :func:`bridge_groups`: the labelled grouping (untouched by the pool), the pool
    grouping, and ``withheld`` = ``sha256 -> reason`` for every pool item that must not be used."""

    labelled: dict[str, str]
    pool: dict[str, str]
    withheld: dict[str, str]


def bridge_groups(
    labelled: Sequence[GroupRecord],
    pool: Sequence[GroupRecord],
    labelled_pairs: Iterable[tuple[str, str]],
    pool_pairs: Iterable[tuple[str, str]],
    bridge_pairs: Iterable[tuple[str, str]],
    *,
    eval_shas: Iterable[str] = (),
) -> PoolGrouping:
    """The pool bridge rule (ROADMAP C.7.6).

    Labelled groups are computed from labelled records and labelled pairs alone, so a pool item
    can never merge two of them. ``bridge_pairs`` are ``(pool_sha, labelled_sha)`` confirmed
    pairs: they are a bipartite check, never union input. A pool item is withheld when it
    (a) has a bridge pair to any labelled image, or (b) shares a group key with a labelled
    group holding an ``eval_shas`` member. Pool groups come from pool records and pool pairs only.
    """
    lab_clusters = dup_clusters([r.sha256 for r in labelled], labelled_pairs)
    lab_groups, _ = split_groups(labelled, lab_clusters)
    pool_clusters = dup_clusters([r.sha256 for r in pool], pool_pairs)
    pool_groups, _ = split_groups(pool, pool_clusters)
    pool_set, lab_set = {r.sha256 for r in pool}, {r.sha256 for r in labelled}
    withheld: dict[str, str] = {}
    for p, q in sorted(bridge_pairs):
        if p in pool_set and q in lab_set:
            withheld.setdefault(p, f"bridge: confirmed duplicate of labelled image {q}")
    eval_set = set(eval_shas)
    eval_keys: dict[str, str] = {}
    for r in sorted(labelled, key=lambda r: r.sha256):
        if r.sha256 in eval_set:
            for key in r.keys:
                eval_keys.setdefault(key, r.sha256)
    for r in pool:
        hit = sorted(k for k in r.keys if k in eval_keys)
        if hit and r.sha256 not in withheld:
            withheld[r.sha256] = (
                f"bridge: shares group key {hit[0]} with labelled eval {eval_keys[hit[0]]}"
            )
    return PoolGrouping(lab_groups, pool_groups, dict(sorted(withheld.items())))


# --------------------------------------------------------------------------- gate


class DedupGateError(RuntimeError):
    """The release leaks: a split group spans splits or upstream test landed in train."""


@dataclass
class GateResult:
    rows: int = 0
    images: int = 0
    groups: int = 0
    ungrouped: list[str] = field(default_factory=list)
    spanning: dict[str, dict[str, int]] = field(default_factory=dict)
    upstream_test_in_train: list[str] = field(default_factory=list)
    allow_ungrouped: bool = False

    @property
    def ok(self) -> bool:
        return (
            not self.spanning
            and not self.upstream_test_in_train
            and (self.allow_ungrouped or not self.ungrouped)
        )

    def as_dict(self) -> dict[str, object]:
        return {
            "ok": self.ok,
            "rows": self.rows,
            "images": self.images,
            "groups": self.groups,
            "ungrouped": len(self.ungrouped),
            "ungrouped_sample": sorted(self.ungrouped)[:20],
            "spanning_groups": len(self.spanning),
            "spanning_sample": dict(sorted(self.spanning.items())[:20]),
            "upstream_test_in_train": len(self.upstream_test_in_train),
            "upstream_test_in_train_sample": sorted(self.upstream_test_in_train)[:20],
        }


def load_groups(path: str | Path) -> tuple[dict[str, str], dict[str, list[str]]]:
    import pyarrow.parquet as pq

    table = pq.read_table(path, columns=["sha256", "split_group_id", "group_upstream_splits"])
    sha_to_group: dict[str, str] = {}
    upstream: dict[str, list[str]] = {}
    for sha, gid, ups in zip(
        table.column("sha256").to_pylist(),
        table.column("split_group_id").to_pylist(),
        table.column("group_upstream_splits").to_pylist(),
        strict=True,
    ):
        sha_to_group[sha] = gid
        if ups:
            upstream[gid] = list(ups)
    return sha_to_group, upstream


def read_release_rows(release_dir: str | Path) -> list[tuple[str, str]]:
    rows: list[tuple[str, str]] = []
    # `release build` writes the per-task manifests to <release>/tasks/ (hf_export and decon read
    # them there); the gate used to look in <release>/manifests/ and so never found a built release.
    manifests = sorted((Path(release_dir) / "tasks").glob("*.tsv"))
    if not manifests:
        raise DedupGateError(f"no tasks/*.tsv under {release_dir}")
    for manifest in manifests:
        with manifest.open() as fh:
            header = fh.readline().rstrip("\n").split("\t")
            if header[:2] != ["image_sha256", "split"]:
                raise DedupGateError(f"{manifest}: unexpected header {header}")
            for line in fh:
                sha, split = line.rstrip("\n").split("\t")[:2]
                # `probe` is general-pretraining's name for the held-out `val` images (builder
                # _to_pretrain_vocabulary), not a split of its own: val here + probe there is
                # one split, not a group spanning two.
                rows.append((sha, "val" if split == "probe" else split))
    return rows


def run_gate(
    rows: Sequence[tuple[str, str]],
    sha_to_group: dict[str, str],
    upstream: dict[str, list[str]],
    *,
    allow_ungrouped: bool = False,
    train: str = "train",
) -> GateResult:
    """Every task manifest row counts: an image in train for one task and test for another
    is leakage for any multi-task model trained on the release."""
    result = GateResult(rows=len(rows), allow_ungrouped=allow_ungrouped)
    splits_of: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    images: set[str] = set()
    for sha, split in rows:
        images.add(sha)
        gid = sha_to_group.get(sha)
        if gid is None:
            result.ungrouped.append(sha)
            gid = "sha:" + sha
        splits_of[gid][split] += 1
    result.images = len(images)
    result.ungrouped = sorted(set(result.ungrouped))
    result.groups = len(splits_of)
    for gid, counts in splits_of.items():
        if len(counts) > 1:
            result.spanning[gid] = dict(counts)
        if train in counts and "test" in upstream.get(gid, ()):
            result.upstream_test_in_train.append(gid)
    return result


def gate_release(
    release_dir: str | Path, groups_path: str | Path, *, allow_ungrouped: bool = False
) -> GateResult:
    sha_to_group, upstream = load_groups(groups_path)
    return run_gate(
        read_release_rows(release_dir), sha_to_group, upstream, allow_ungrouped=allow_ungrouped
    )


def write_gate_report(result: GateResult, path: str | Path) -> None:
    Path(path).write_text(json.dumps(result.as_dict(), indent=2, sort_keys=True) + "\n")

"""IMOS AUV pool manifest (r34): per-dive frame selection, rank order and summary. Metadata only.

Per dive: every ``i*_subsample20/`` frame, else every 20th ``i*_gtif/`` frame in time order. When a
dive has both cameras only the left colour one is kept. Rank order is a round-robin over campaigns
(each campaign a round-robin over its dives, each dive in bit-reversal order along its time
line), so any prefix spreads over every campaign, dive and stretch of time."""

from __future__ import annotations

import csv
import io
import re
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from typing import Any
from urllib.parse import quote

from .pool_imos_s3 import S3Client

ROOT = "IMOS/AUV/"
CAMPAIGNS = [
    "GBR200709",
    "GBR201102",
    "GBR201107",
    "GBR201212",
    "GBR201312",
    "GBR201509",
    "CoralSea202008",
    "EMR202001",
    "Ningaloo200705",
    "Ningaloo201203",
    "Ningaloo201709",
    "Ningaloo201904",
    "ScottReef200907",
    "ScottReef201108",
    "ScottReef201503",
    "SolitaryIs201208",
]
REGION = "GBR/Australia"  # the existing pool label (pangaea-roelfsema-pool); see the r34 report
REGION_WA = "WA/EIO"  # eastern Indian Ocean reefs (r35): Ningaloo and Scott Reef campaigns
WA_PREFIXES = ("Ningaloo", "ScottReef")


def region_for_campaign(campaign: str) -> str:
    """Ningaloo x3 and Scott Reef x3 -> ``WA/EIO``; every other campaign -> GBR/Australia."""
    return REGION_WA if campaign.startswith(WA_PREFIXES) else REGION


STRIDE = 20
NAV_MAX_BYTES = 5_000_000
CAP_BYTES = 300_000_000_000
IMAGE_EXT = (".tif", ".tiff", ".jpg", ".jpeg", ".png")
_CAMERA = re.compile(r"_([A-Za-z]{2}\d*)\.[A-Za-z]+$")
_STAMP = re.compile(r"(\d{8})_(\d{6})")
RANK_PREFIXES = (10_000, 25_000, 50_000, 100_000)


@dataclass(frozen=True)
class Frame:
    key: str
    bytes: int
    campaign: str
    dive: str
    timestamp: str | None
    source_dir: str  # subsample20 | gtif
    camera: str | None
    lat: float | None = None
    lon: float | None = None
    depth_m: float | None = None


def camera_of(key: str) -> str | None:
    m = _CAMERA.search(key.rsplit("/", 1)[-1])
    return m.group(1) if m else None


def timestamp_of(key: str) -> str | None:
    m = _STAMP.search(key.rsplit("/", 1)[-1])
    if not m:
        return None
    d, t = m.groups()
    return f"{d[:4]}-{d[4:6]}-{d[6:]}T{t[:2]}:{t[2:4]}:{t[4:]}"


def preferred_camera(cams: Sequence[str | None]) -> str | None:
    """Left colour camera (``LC*``) when present; else the first colour (``?C*``), else None
    (None = keep every file: nothing tells the cameras apart)."""
    seen = sorted({c for c in cams if c})
    for pattern in (r"^LC", r"^.C"):
        hit = [c for c in seen if re.match(pattern, c)]
        if hit:
            return hit[0]
    return None


def select_dive_frames(
    campaign: str, dive: str, groups: Mapping[str, Sequence[tuple[str, int]]]
) -> list[Frame]:
    """``groups``: ``subsample20`` / ``gtif`` -> (key, bytes). Time-ordered frames of one dive."""
    sub = [x for x in groups.get("subsample20", ()) if x[0].lower().endswith(IMAGE_EXT)]
    if sub:
        name, files, stride = "subsample20", sub, 1
    else:
        name = "gtif"
        files = [x for x in groups.get("gtif", ()) if x[0].lower().endswith(IMAGE_EXT)]
        stride = STRIDE
    cam = preferred_camera([camera_of(k) for k, _ in files])
    if cam is not None:
        files = [x for x in files if camera_of(x[0]) == cam]
    files = sorted(files, key=lambda x: (timestamp_of(x[0]) or "", x[0]))[::stride]
    return [Frame(k, n, campaign, dive, timestamp_of(k), name, camera_of(k)) for k, n in files]


def parse_nav(text: str) -> dict[str, tuple[float | None, float | None, float | None]]:
    """``image basename -> (lat, lon, depth)`` from an AUV ``*_latlong.csv`` (header line starts
    ``year,month,``); anything unparsable gives an empty map."""
    lines = text.splitlines()
    start = next(
        (i for i, ln in enumerate(lines) if ln.replace(" ", "").startswith("year,month")), None
    )
    if start is None:
        return {}
    out: dict[str, tuple[float | None, float | None, float | None]] = {}
    rows = csv.reader(io.StringIO("\n".join(lines[start:])), skipinitialspace=True)
    head = [h.strip().lower() for h in next(rows)]
    need = ("latitude", "longitude", "depth", "leftimage")
    if not all(c in head for c in need):
        return {}
    ix = {c: head.index(c) for c in need}

    def num(v: str) -> float | None:
        try:
            return float(v)
        except ValueError:
            return None

    for r in rows:
        if len(r) > max(ix.values()) and r[ix["leftimage"]].strip():
            out[r[ix["leftimage"]].strip()] = (
                num(r[ix["latitude"]]),
                num(r[ix["longitude"]]),
                num(r[ix["depth"]]),
            )
    return out


def with_nav(frames: Sequence[Frame], nav: Mapping[str, tuple[Any, Any, Any]]) -> list[Frame]:
    out = []
    for f in frames:
        hit = nav.get(f.key.rsplit("/", 1)[-1])
        out.append(replace(f, lat=hit[0], lon=hit[1], depth_m=hit[2]) if hit else f)
    return out


def van_der_corput_order(n: int) -> list[int]:
    """0..n-1 ordered so every prefix is evenly spread (bit-reversal of the index)."""
    bits = max(1, (n - 1).bit_length())
    order = sorted(range(1 << bits), key=lambda i: int(format(i, f"0{bits}b")[::-1], 2))
    return [i for i in order if i < n]


def rank_frames(frames: Sequence[Frame]) -> list[Frame]:
    """Round-robin campaign -> dive -> evenly spaced frame. Deterministic (names sorted)."""
    by_dive: dict[str, dict[str, list[Frame]]] = defaultdict(lambda: defaultdict(list))
    for f in frames:
        by_dive[f.campaign][f.dive].append(f)
    lanes: list[list[Frame]] = []
    for camp in sorted(by_dive):
        dives = []
        for dive in sorted(by_dive[camp]):
            fs = sorted(by_dive[camp][dive], key=lambda f: (f.timestamp or "", f.key))
            dives.append([fs[i] for i in van_der_corput_order(len(fs))])
        lanes.append(round_robin(dives))
    return round_robin(lanes)


def round_robin(lists: Sequence[Sequence[Frame]]) -> list[Frame]:
    out: list[Frame] = []
    for i in range(max((len(x) for x in lists), default=0)):
        out += [x[i] for x in lists if i < len(x)]
    return out


def truncate_at(frames: Sequence[Frame], cap_bytes: int = CAP_BYTES) -> list[Frame]:
    out, total = [], 0
    for f in frames:
        if total + f.bytes > cap_bytes:
            break
        out.append(f)
        total += f.bytes
    return out


def summary_rows(ranked: Sequence[Frame], untruncated: Sequence[Frame]) -> list[dict[str, Any]]:
    """Per campaign (truncated manifest) plus cumulative rows at the rank prefixes."""
    rows: list[dict[str, Any]] = []
    for camp in sorted({f.campaign for f in untruncated}):
        sel = [f for f in ranked if f.campaign == camp]
        rows.append(
            {
                "kind": "campaign",
                "name": camp,
                "dives": len({f.dive for f in sel}),
                "frames": len(sel),
                "gb": round(sum(f.bytes for f in sel) / 1e9, 3),
                "frames_before_cap": sum(f.campaign == camp for f in untruncated),
            }
        )
    rows.append(
        {
            "kind": "campaign",
            "name": "TOTAL",
            "dives": len({(f.campaign, f.dive) for f in ranked}),
            "frames": len(ranked),
            "gb": round(sum(f.bytes for f in ranked) / 1e9, 3),
            "frames_before_cap": len(untruncated),
        }
    )
    for n in (*RANK_PREFIXES, len(ranked)):
        pre = ranked[:n]
        rows.append(
            {
                "kind": "prefix",
                "name": f"first_{len(pre)}" if n != len(ranked) else "all",
                "dives": len({(f.campaign, f.dive) for f in pre}),
                "frames": len(pre),
                "gb": round(sum(f.bytes for f in pre) / 1e9, 3),
                "frames_before_cap": "",
            }
        )
    return rows


def count_types(frames: Sequence[Frame]) -> dict[str, int]:
    return dict(Counter(f.source_dir for f in frames))


def object_url(key: str) -> str:
    return quote(key, safe="/")


def list_dive(client: S3Client, campaign: str, dpre: str) -> list[Frame]:
    """Selected frames of one dive (with nav coordinates when a small nav csv exists)."""
    dive = dpre.rstrip("/").rsplit("/", 1)[-1]
    _, subs = client.list_all(dpre, delimiter="/")
    groups: dict[str, list[tuple[str, int]]] = {}
    for sp in sorted(subs):
        leaf = sp.rstrip("/").rsplit("/", 1)[-1]
        for tag in ("subsample20", "gtif"):
            if re.match(rf"^i.*_{tag}$", leaf):
                keys, _ = client.list_all(sp)
                groups.setdefault(tag, []).extend(keys)
    fs = select_dive_frames(campaign, dive, groups)
    if not fs:
        return []
    keys, _ = client.list_all(f"{dpre}track_files/", delimiter="/")
    nav = [k for k in sorted(keys) if k[0].endswith("_latlong.csv") and k[1] <= NAV_MAX_BYTES]
    if nav:
        text = client.get(object_url(nav[0][0])).decode("utf-8", "replace")
        fs = with_nav(fs, parse_nav(text))
    return fs


def list_campaign(client: S3Client, campaign: str, workers: int = 8) -> list[Frame]:
    """All selected frames of one campaign (metadata only); dives are listed concurrently, the
    client keeps the total at <= 4 requests/s. A dive without images contributes nothing."""
    _, dives = client.list_all(f"{ROOT}{campaign}/", delimiter="/")
    real = [d for d in sorted(dives) if d.rstrip("/").rsplit("/", 1)[-1].startswith("r")]
    with ThreadPoolExecutor(workers) as pool:
        parts = list(pool.map(lambda d: list_dive(client, campaign, d), real))
    return [f for part in parts for f in part]

"""``curate audit --html``: self-contained blind review pages (no server, no external scripts)."""

from __future__ import annotations

import base64
import hashlib
import io
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from ..gates.pool_config import PoolConfig
from .audit_pool import REVIEW_COLUMNS, _rank

_CSS = (
    "body{font:15px system-ui,sans-serif;margin:0;background:#111;color:#eee;text-align:center}"
    "header{padding:8px;background:#222}#img{max-width:96vw;max-height:78vh;margin-top:8px}"
    "#v{font-size:20px;margin:6px}button,input{font-size:15px;margin:2px}small{color:#aaa}"
)
_JS = """
const D=JSON.parse(document.getElementById('d').textContent),K=D.key;let i=0,S={},who='';
try{S=JSON.parse(localStorage.getItem(K+':s')||'{}');who=localStorage.getItem(K+':who')||''}catch(e){}
const $=id=>document.getElementById(id);$('who').value=who;
function save(){try{localStorage.setItem(K+':s',JSON.stringify(S));
localStorage.setItem(K+':who',$('who').value)}catch(e){}}
function show(){const it=D.items[i];$('img').src=it.img;const v=S[it.id];
$('v').textContent=v?v.verdict:'(no verdict)';
const n=Object.keys(S).filter(k=>S[k].verdict).length;
$('c').textContent='image '+(i+1)+' / '+D.items.length+' - reviewed '+n+' / '+D.items.length}
function set(v){const it=D.items[i];S[it.id]={verdict:v,at:new Date().toISOString()};save();
if(i<D.items.length-1)i++;show()}
function mv(d){i=Math.min(D.items.length-1,Math.max(0,i+d));show()}
document.addEventListener('keydown',e=>{if(e.target.id==='who'||e.ctrlKey||e.metaKey)return;
const k=e.key.toLowerCase();if(k==='r')set('reef');else if(k==='n')set('non-reef');
else if(k==='u')set('unsure');else if(e.key==='ArrowLeft')mv(-1);
else if(e.key==='ArrowRight')mv(1)});
$('who').addEventListener('input',save);
function exp(){const who=$('who').value.trim();
const rows=[D.cols.join('\\t')].concat(D.items.map(it=>{const s=S[it.id]||{};
return D.cols.map(c=>c==='verdict'?(s.verdict||''):c==='reviewer'?who:c==='reviewed_at'?(s.at||''):
(it.row[c]||'')).join('\\t')}));
const a=document.createElement('a');
a.href=URL.createObjectURL(new Blob([rows.join('\\n')+'\\n'],{type:'text/tab-separated-values'}));
a.download=D.tsv;document.body.appendChild(a);a.click();a.remove()}
show();
"""


def thumbnail(path: Path, px: int, quality: int) -> bytes:
    from PIL import Image, ImageOps

    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        im.thumbnail((px, px))
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=quality)
    return buf.getvalue()


def _blind_row(item: Mapping[str, Any]) -> dict[str, str]:
    """Row data embedded in the page: no group and no exclusion reason, not even as empty keys."""
    return {c: str(item.get(c) or "") for c in REVIEW_COLUMNS if c != "verdict"}


def _page(title: str, key: str, tsv: str, items: list[dict[str, Any]]) -> str:
    data = json.dumps(
        {"key": key, "tsv": tsv, "cols": list(REVIEW_COLUMNS), "items": items},
        separators=(",", ":"),
    ).replace("<", "\\u003c")
    return (
        f"<!doctype html><html><head><meta charset=utf-8><title>{title}</title>"
        f"<style>{_CSS}</style></head><body><header><b>{title}</b><br>"
        "<span id=c></span><br>reviewer <input id=who size=16> "
        "<button onclick=exp()>Export TSV</button><br>"
        "<small>r = reef, n = non-reef, u = unsure, left/right arrows = move. "
        "Progress is saved in this browser only.</small></header>"
        f"<div><img id=img alt=''></div><div id=v></div>"
        f'<script id=d type="application/json">{data}</script><script>{_JS}</script>'
        "</body></html>"
    )


def write_review_pages(
    pool_dir: Path,
    sample: Sequence[Mapping[str, Any]],
    source: str,
    out_dir: Path,
    cfg: PoolConfig,
    seed: int,
    trial: bool,
) -> list[tuple[Path, int, int]]:
    """Write one (or, above ``audit_max_file_mb``, several) pages; returns (path, bytes, images)."""
    # Blind order: kept and dropped interleaved by a seeded rank independent of the group.
    ordered = sorted(sample, key=lambda r: _rank(seed, "order:" + str(r["item_id"])))
    limit = cfg.audit_max_file_mb * 1_000_000 * 0.9  # headroom for the page shell
    parts: list[list[dict[str, Any]]] = [[]]
    size = 0
    for r in ordered:
        raw = thumbnail(
            pool_dir / str(r["relative_path"]), cfg.audit_thumb_px, cfg.audit_jpeg_quality
        )
        img = "data:image/jpeg;base64," + base64.b64encode(raw).decode()
        if parts[-1] and size + len(img) > limit:
            parts.append([])
            size = 0
        parts[-1].append({"id": r["item_id"], "img": img, "row": _blind_row(r)})
        size += len(img)
    out_dir.mkdir(parents=True, exist_ok=True)
    sample_digest = hashlib.sha256(
        "\n".join(sorted(str(r["item_id"]) for r in sample)).encode()
    ).hexdigest()[:12]
    written = []
    for n, items in enumerate(parts, 1):
        suffix = f"-part{n}of{len(parts)}" if len(parts) > 1 else ""
        stem = f"audit-{source}{suffix}"
        label = ("TRIAL - " if trial else "") + f"curation audit: {source}"
        if suffix:
            label += f" (part {n} of {len(parts)})"
        path = out_dir / f"{stem}.html"
        key = f"mdaudit:{source}:{n}:{sample_digest}"
        path.write_text(_page(label, key, f"{stem}.tsv", items), encoding="utf-8")
        written.append((path, path.stat().st_size, len(items)))
    return written

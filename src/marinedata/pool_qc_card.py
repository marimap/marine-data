"""The pretrain-pool dataset-card "Curation and QC" section, rendered from the pool directory.

Everything comes from files the build already wrote: ``pool-context.json`` (P5 audit records,
dedup run), ``lowvis-rule.json`` (the seatizen rule and its fit/eval numbers), ``pool.parquet``
(final counts) and, when present, the plan file ``<pool>/plan.yaml`` (excluded sources, cascade-off
evidence, P5 mode). No personal names: reviews are "one maintainer".
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .curate.pool_plan import load_plan
from .gates.pool_config import PoolConfig
from .gates.pool_load import read_rows

PLAN_NAME = "plan.yaml"


def _fmt(x: Any, nd: int = 3) -> str:
    return "n/a" if x is None else f"{x:.{nd}f}"


def _p5_table(audits: Mapping[str, Any], excluded: Mapping[str, str]) -> list[str]:
    lines = [
        "| Source | Kept (decided) | Content-dropped (decided) | Kept precision | Unsure | "
        "Dropped-reef | Dropped-reef mode | Verdict | Sheet sha256 |",
        "|---|---:|---:|---:|---:|---:|---|---|---|",
    ]
    for source in sorted(audits):
        a = audits[source]
        if source in excluded:
            lines.append(
                f"| {source} | excluded (`{excluded[source]}`) | | | | | | {a.get('verdict')} "
                f"(record stands, not in the release) | `{a.get('sheet_sha256', '')}` |"
            )
            continue
        kept = a.get("n_kept_decided")
        dropped = a.get("n_dropped_decided", a.get("dropped_decided"))
        lines.append(
            f"| {source} | {kept} | {dropped} | {_fmt(a.get('precision'))} | {a.get('unsure')} | "
            f"{_fmt(a.get('dropped_reef'))} | {a.get('dropped_reef_mode', 'gating')} | "
            f"{a.get('verdict')} | `{a.get('sheet_sha256', '')}` |"
        )
    return lines


def _reef(audit: Mapping[str, Any]) -> int:
    return round(float(audit.get("precision") or 0) * int(audit.get("n_kept_decided") or 0))


def _lowvis_paragraphs(pool: Path, plan: Mapping[str, Any], audits: Mapping[str, Any]) -> list[str]:
    """One fitted-rule paragraph (from ``lowvis-rule.json``) plus one sentence for every other
    source that reuses the same thresholds unchanged. The fitted source is ``lv["source"]``, or
    the only rule of the plan for a file written before that key existed."""
    rules: Mapping[str, Mapping[str, float]] = plan.get("low_visibility_rules", {})
    lv_file = pool / "lowvis-rule.json"
    if not rules or not lv_file.is_file():
        return []
    lv = json.loads(lv_file.read_text())
    fitted = lv.get("source") or (next(iter(rules)) if len(rules) == 1 else None)
    if fitted not in rules:
        return []
    ev, fit, base = lv["eval"], lv["fit"], lv["no_filter"]["eval"]
    feats = " and ".join(f"{k} >= {v:.4g}" for k, v in sorted(rules[fitted].items()))
    out = [
        f"**Low-visibility rule ({fitted}).** Rows are excluded `low_visibility` unless "
        f"{feats}. Fitted on a seeded by-session fit/eval split (seed {lv['seed']}; "
        f"{lv['items']['fit']} fit / {lv['items']['eval']} eval items). Fit half: "
        f"{fit['kept']} kept, reef/decided {_fmt(fit['reef_decided'])}, unsure "
        f"{fit['unsure_share']:.1%}. Eval half: {ev['kept']} kept, reef/decided "
        f"{_fmt(ev['reef_decided'])}, unsure {ev['unsure_share']:.1%} (without the rule: "
        f"{base['kept']} kept, unsure {base['unsure_share']:.1%}).",
        "",
    ]
    reused = [s for s, r in sorted(rules.items()) if s != fitted and dict(r) == dict(rules[fitted])]
    for source in reused:
        a = audits.get(source, {})
        out += [
            f"{plan.get('name', 'The plan')} applies the same rule unchanged (not refitted) to "
            f"`{source}`, whose P5 audit "
            f"{'passed' if a.get('verdict') == 'PASS' else 'did not pass'} (kept-precision "
            f"{_fmt(a.get('precision'))}, {_reef(a)}/{a.get('n_kept_decided')} "
            "decided).",
            "",
        ]
    return out


def qc_section(pool_dir: Path | str, cfg: PoolConfig, plan_path: Path | str | None = None) -> str:
    pool = Path(pool_dir)
    ctx = json.loads((pool / "pool-context.json").read_text())
    audits: Mapping[str, Any] = ctx.get("audits", {})
    plan_file = Path(plan_path) if plan_path else pool / PLAN_NAME
    plan = load_plan(plan_file) if plan_file.is_file() else {}
    excluded = plan.get("excluded_sources", {})
    kept = [r for r in read_rows(pool) if not str(r.get("excluded_reason") or "").strip()]
    by_source = Counter(r["source_id"] for r in kept)
    by_region = Counter(r["region"] for r in kept)
    run = ctx.get("dedup_run", {})
    p5 = plan.get("p5", {})
    informational = p5.get("dropped_reef") == "informational"

    out = [
        "## Curation and QC (pretrain-pool)",
        "",
        "**P5 rubric.** One reviewer labels each sampled image. `r` = a usable underwater benthic "
        "image, including sand, rock, rubble and seagrass. `n` = out of water, open water, a "
        "slate filling the frame, or unusable. `u` = in between.",
        "",
        "**P5 method.** A random sample per source, reviewed by one maintainer; every sheet is "
        "stored and its sha256 recorded (table below). Two hard gates per source: kept precision "
        f">= {cfg.audit_min_precision} and unsure <= {cfg.audit_max_unsure_share:.0%} among kept "
        "images. "
        + (
            "Dropped-reef (the share of images a content filter dropped that the reviewer "
            "judged `r`) is informational for this pool: computed and reported, never failing the "
            f"gate ({p5.get('reason', '')}). Decided by {p5.get('decided_by', 'the maintainer')} "
            f"on {p5.get('date', '')}."
            if informational
            else f"Dropped-reef must be <= {cfg.audit_max_dropped_reef}."
        ),
        "",
        *_p5_table(audits, excluded),
        "",
    ]
    for source, reason in sorted(excluded.items()):
        out += [
            f"**Excluded source.** `{source}` is out of the release (`{reason}`): its P5 sample "
            "could not be used. A region that only this source covered is empty in this release "
            "(here: Caribbean).",
            "",
        ]
    out += _lowvis_paragraphs(pool, plan, audits)
    off = sorted(plan.get("cascade_off_sources", {}))
    out += [
        "**Cascade and privacy.** The blurry / near_empty cascade is off for "
        + (", ".join(f"`{s}`" for s in off) if off else "no source")
        + " (the P5 sample showed its drops were reef). Privacy (face) drops are intentional "
        "whatever the image shows, and are not scored.",
        "",
        f"**Dedup and caps.** SSCD near-duplicate removal at cosine >= "
        f"{run.get('min_cos', 'n/a')}; at most {cfg.max_source_share:.0%} of the pool per source "
        f"and {cfg.max_region_share:.0%} per region. Final: {sum(by_source.values())} images.",
        "",
        "| Source | Images |",
        "|---|---:|",
        *(f"| {s} | {n} |" for s, n in sorted(by_source.items())),
        "",
        "| Region | Images |",
        "|---|---:|",
        *(f"| {r} | {n} |" for r, n in sorted(by_region.items(), key=lambda kv: str(kv[0]))),
        "",
    ]
    return "\n".join(out)

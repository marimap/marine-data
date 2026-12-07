"""pool assemble: per-record attribution parsing, non-null refusal, row building, dedup stage."""

from __future__ import annotations

import io
from types import SimpleNamespace

import pytest
from PIL import Image

from marinedata.pool_assemble import AssembleError, build_rows, find_table, tdm_signal
from marinedata.pool_attribution import (
    AttributionError,
    parse_attribution,
    record_attribution,
    source_creator,
)

PANGAEA = (
    "Roelfsema, Christiaan M; Kovacs, Eva M (2022): Georeferenced photographs of benthic "
    "photoquadrats, May, 2019 [dataset]. PANGAEA, https://doi.org/10.1594/PANGAEA.953063"
)
DATAVERSE = (
    "Bilodeau, Silman, Schwartz (2021), DEAC underwater camera reef photos, Harvard Dataverse, "
    "doi:10.7910/DVN/5IOMOW, CC0 1.0"
)
ZENODO = (
    'Matteo Contini; Victor Illien; "Underwater images, Hermitage - 2023-09-26"; '
    "doi:10.5281/zenodo.11411623"
)


def _src(**kw):
    base = {
        "name": "Source name",
        "citation": "Doe et al., A Dataset, doi:10.1/x",
        "homepage": "https://example.org/ds",
        "rights_holder": None,
        "licence": SimpleNamespace(
            id="CC-BY-4.0",
            url="https://creativecommons.org/licenses/by/4.0/",
            tier=SimpleNamespace(value="T1_PERMISSIVE"),
        ),
        "verification": SimpleNamespace(verified_on="2026-11-13"),
        "location_sensitive": False,
    }
    return SimpleNamespace(**{**base, **kw})


def test_parse_pangaea_citation_into_fields():
    a = parse_attribution(PANGAEA)
    assert a.creator == "Roelfsema, Christiaan M; Kovacs, Eva M"
    assert a.title.startswith("Georeferenced photographs") and a.title.endswith("May, 2019")
    assert (a.year, a.doi) == (2022, "10.1594/PANGAEA.953063")
    assert a.url == "https://doi.org/10.1594/PANGAEA.953063"


def test_parse_dataverse_zenodo_and_hf_lines():
    d = parse_attribution(DATAVERSE)
    assert (d.creator, d.year, d.doi) == ("Bilodeau, Silman, Schwartz", 2021, "10.7910/DVN/5IOMOW")
    assert d.title == "DEAC underwater camera reef photos"
    z = parse_attribution(ZENODO)
    assert z.creator == "Matteo Contini; Victor Illien" and z.doi == "10.5281/zenodo.11411623"
    assert z.title == "Underwater images, Hermitage - 2023-09-26" and z.year is None
    h = parse_attribution("wildflow sweet-corals, doi:10.57967/hf/5162, CC-BY-4.0")
    assert h.doi == "10.57967/hf/5162" and h.creator is None


def test_source_creator_rules():
    assert source_creator(_src()) == "Doe et al."
    assert source_creator(_src(citation="wildflow, sweet-corals, doi:10.1/x")) == "wildflow"
    assert source_creator(_src(citation="Div, PIFSC (2026). NCRMP, doi:10.1/y")) == "Div, PIFSC"
    assert source_creator(_src(rights_holder="Holder")) == "Holder"


def test_record_attribution_prefers_table_columns_then_string_then_source():
    row = {"source_id": "s", "id": "1"}
    got = record_attribution(row, _src(), {"attribution": PANGAEA, "creator": "Explicit"})
    assert got["creator"] == "Explicit" and got["year"] == 2022
    assert got["upstream_url"] == "https://doi.org/10.1594/PANGAEA.953063"
    assert got["license_url"] == "https://creativecommons.org/licenses/by/4.0/"
    plain = record_attribution(row, _src(), {"attribution": "nothing parseable"})
    assert plain["creator"] == "Doe et al." and plain["upstream_url"] == "https://example.org/ds"
    assert plain["doi"] is None and plain["title"] == "Source name"


def test_record_attribution_refuses_null_creator_licence_or_url():
    row = {"source_id": "s", "id": "1"}
    with pytest.raises(AttributionError, match="creator"):
        record_attribution(row, _src(citation=None, rights_holder=None), {"attribution": "x"})
    with pytest.raises(AttributionError, match="upstream_url"):
        record_attribution(row, _src(homepage=None), {"attribution": "x"})
    nolic = _src(licence=SimpleNamespace(id="CC-BY-4.0", url=None, tier=None))
    with pytest.raises(AttributionError, match="license_url"):
        record_attribution(row, nolic, {"attribution": PANGAEA})


def _status(i, **kw):
    return {
        "source_id": "s", "item_id": f"i{i}", "url": "https://media.example.org/a.jpg",
        "status": "fetched", "image_sha256": f"{i:064x}", "path": f"images/{i}.jpg",
        "excluded_reason": "", **kw,
    }  # fmt: skip


def test_build_rows_carries_per_record_attribution_and_keeps_failed_rows():
    reg = SimpleNamespace(source=lambda sid: _src())
    meta = {"region": "r", "attribution": PANGAEA, "lat": "1.5", "lon": None, "datetime": None}
    tables = {"s": {f"i{i}": {"id": f"i{i}", "split_group": "g", **meta} for i in range(3)}}
    status = [_status(0), _status(1, status="failed", image_sha256=None, path=None),
              _status(2, status="not_in_shard")]  # fmt: skip
    rows = build_rows(status, tables, reg, {"media.example.org": {"host": "media.example.org"}})
    assert [r["id"] for r in rows] == ["i0", "i1"]
    assert rows[0]["doi"] == "10.1594/PANGAEA.953063" and rows[0]["tdm_signal"] == "none"
    assert rows[1]["excluded_reason"] == "fetch_failed" and len(rows[1]["image_sha256"]) == 64
    assert rows[0]["source_creator"] == "Doe et al." and rows[0]["lat"] == 1.5


def test_build_rows_refuses_a_row_missing_from_the_table():
    with pytest.raises(AssembleError, match="not in the metadata table"):
        build_rows([_status(0)], {"s": {}}, SimpleNamespace(source=lambda s: _src()), {})


def test_tdm_signal_unknown_when_host_has_no_policy_row():
    assert tdm_signal({}, "h") == "unknown"
    assert tdm_signal({"h": {"tdmrep_reserved": True}}, "h") == "reserved"


def test_find_table_first_directory_wins_and_raises_when_absent(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir(), b.mkdir()
    (b / "metadata-s.parquet").write_bytes(b"")
    assert find_table("s", [a, b]) == b / "metadata-s.parquet"
    with pytest.raises(AssembleError):
        find_table("zz", [a, b])


def test_dedup_stage_marks_the_second_copy_and_keeps_both_rows(tmp_path):
    from marinedata.pool_stages import run_dedup_decon

    (tmp_path / "images").mkdir()
    rows = []
    for i, shade in enumerate((10, 10, 200)):
        im = Image.new("RGB", (64, 64), (shade, shade, shade))
        for x in range(0, 64, 8):  # a structure so the phash is not flat
            for y in range(0, 64, 8):
                if (x // 8 + y // 8 + shade) % 3 == 0:
                    im.paste((255 - shade, 0, shade), (x, y, x + 8, y + 8))
        buf = io.BytesIO()
        im.save(buf, "PNG")
        (tmp_path / "images" / f"{i}.png").write_bytes(buf.getvalue())
        rows.append({"id": str(i), "image_sha256": f"{i:064x}", "status": "fetched",
                     "excluded_reason": None, "image_path": f"images/{i}.png",
                     "curation_reasons": [], "dup_cluster_id": None})  # fmt: skip
    out, e_pool, e_eval, flags = run_dedup_decon(rows, tmp_path, "exact", [])
    assert len(out) == 3 and e_pool.shape == (3, 256) and e_eval.shape == (0, 256) and flags == 0
    assert out[0]["excluded_reason"] is None
    assert out[1]["excluded_reason"] == f"dup:{out[1]['dup_cluster_id']}"
    assert rows[1]["excluded_reason"] is None  # inputs are not mutated


def test_cli_assemble_without_fetch_status_exits_1(tmp_path, capsys):
    from marinedata.cli import build_parser

    args = build_parser().parse_args(
        [
            "pool",
            "assemble",
            "--pool-dir",
            str(tmp_path),
            "--metadata",
            str(tmp_path),
            "--embedding",
            "phash",
        ]
    )
    assert args.func(args) == 1
    assert "pool fetch" in capsys.readouterr().err


def test_restamp_hosts_fills_shard_rows_from_spec():
    from marinedata.pool_assemble import restamp_hosts

    policy = {"huggingface.co": {"tdmrep_reserved": None}}
    rows = [
        {"source_id": "ncrmp-pacific-pool", "download_host": None, "tdm_signal": "unknown"},
        {"source_id": "x", "download_host": "zenodo.org", "tdm_signal": "none"},
    ]
    out = restamp_hosts(rows, policy)
    assert out[0]["download_host"] == "huggingface.co" and out[0]["tdm_signal"] == "none"
    assert out[1] == rows[1] and rows[0]["tdm_signal"] == "unknown"
    reserved = restamp_hosts(rows[:1], {"huggingface.co": {"tdmrep_reserved": True}})
    assert reserved[0]["tdm_signal"] == "reserved"

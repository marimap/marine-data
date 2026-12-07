"""Registry + ingest-spec invariants for the unlabeled pretrain-pool sources (r2b, offline)."""

from __future__ import annotations

import fnmatch
from pathlib import Path

import pytest
import yaml

from marinedata import Registry
from marinedata.enums import Tier
from marinedata.harvest.config import validate_spec_block
from marinedata.ingest_source import IngestSpec

ROOT = Path(__file__).resolve().parents[1]
SPECS = ROOT / "registry" / "ingest-specs"
POOL_IDS = (
    "seatizen-sessions",
    "sweet-corals-pool",
    "ncrmp-pacific-pool",
    "usgs-p1whktrd",
    "pangaea-roelfsema-pool",
    "belize-deac-pool",
    "imos-auv-pool",
)
ALLOWED_TIERS = {Tier.OWN, Tier.PERMISSIVE}  # D9: v1 pool is T0/T1 only
REGION_LABEL = {
    "seatizen-sessions": "WIO",
    "sweet-corals-pool": "Coral Triangle",
    "ncrmp-pacific-pool": "US Pacific",
    "usgs-p1whktrd": "Florida",
    "pangaea-roelfsema-pool": "GBR/Australia",
    "belize-deac-pool": "Caribbean",
    "imos-auv-pool": "GBR/Australia",
}


@pytest.fixture(scope="module")
def registry() -> Registry:
    return Registry.load()


def _spec(source_id: str) -> IngestSpec:
    return IngestSpec.load(SPECS / f"{source_id}.yaml")


def test_pool_sources_are_tagged_and_registered(registry: Registry) -> None:
    tagged = {s.id for s in registry if "pretrain-pool" in s.tags}
    assert set(POOL_IDS) <= tagged


@pytest.mark.parametrize("sid", POOL_IDS)
def test_registry_entry(registry: Registry, sid: str) -> None:
    src = registry.source(sid)
    assert src.licence.tier in ALLOWED_TIERS, f"{sid}: {src.licence.tier}"
    assert src.coverage.regions, f"{sid}: region column is mandatory"
    assert all(r.value != "unknown" for r in src.coverage.regions)
    assert src.verification.verified_by and "human reviewer pending" in src.verification.verified_by
    assert src.licence_evidence and src.citation and src.homepage
    assert "general-pretraining" in {c.value for c in src.capabilities}
    assert not src.annotations, "pool sources carry no labels"


@pytest.mark.parametrize("sid", POOL_IDS)
def test_ingest_spec(registry: Registry, sid: str) -> None:
    spec = _spec(sid)
    assert spec.id == sid
    assert spec.access_class == "open"
    assert spec.attribution.strip() and spec.citation.strip() and spec.licence_evidence
    # harvest block: validated, hosts listed, blocks (never skips) on a reservation
    assert not validate_spec_block(spec.harvest)
    assert spec.harvest["policy_hosts"], f"{sid}: harvest.policy_hosts is empty"
    assert spec.harvest["on_tdm_reserved"] == "block-source"
    pool = spec.params["pool"]
    assert pool["region"] == REGION_LABEL[sid]
    assert pool["attribution_fields"]
    assert "{" in pool["split_group"], "split_group is a key template"
    # allowed licences are T0/T1 ids of the licence table
    assert registry.source(sid).licence.id in pool["allowed_licences"]


def test_seatizen_refuses_everything_but_ccby_and_skips_aerial() -> None:
    p = _spec("seatizen-sessions").params
    assert p["allowed_licenses"] == ["cc-by-4.0"]
    assert p["pool"]["exclude_platforms"] == ["UAV", "KITE"]
    assert p["pool"]["held_out_groups_from"] == "seatizen-seg"
    assert p["version"] and p["records_csv"].startswith("https://zenodo.org/")
    assert len(p["records"]) == len(set(p["records"]))


def test_sweet_corals_excludes_farm_and_corrected_copies() -> None:
    p = _spec("sweet-corals-pool").params
    inc, exc = p["include"], p["exclude"]

    def kept(key: str) -> bool:
        hit = any(fnmatch.fnmatch(key, g) for g in inc)
        return hit and not any(fnmatch.fnmatch(key, g) for g in exc)

    assert kept("indonesia_tabuhan_p2_20250210/raw/Q8_Left/GPAB3785.JPG")
    assert kept("_indonesia_tabuhan_p1_20250210/raw/GOPR0001.JPG")
    assert not kept("indonesia_banyuwangi_farm_20250211/raw/GPAB0001.JPG")
    assert not kept("_indonesia_tabuhan_p1_20250210/corrected/GOPR0001.jpg")
    assert not kept("indonesia_tabuhan_p2_20250210/splats/a.ply")
    assert len(p["revision"]) == 40


def test_ncrmp_takes_images_only() -> None:
    p = _spec("ncrmp-pacific-pool").params
    assert p["include"] == ["train-images-*.tar"]
    assert "points.csv" in p["exclude"] and p["pool"]["labels_used"] == "none"
    assert not any(fnmatch.fnmatch("points.csv", g) for g in p["include"])


def test_usgs_is_registered_but_names_its_blocked_hosts() -> None:
    spec = _spec("usgs-p1whktrd")
    # ScienceBase is Content-Signal ai-train=no (reserved): the policy gate blocks this source
    assert "www.sciencebase.gov" in spec.harvest["policy_hosts"]
    raw = yaml.safe_load((ROOT / "registry" / "sources" / "pool-unlabeled.yaml").read_text())
    entry = next(s for s in raw["sources"] if s["id"] == "usgs-p1whktrd")
    assert "BLOCKED" in entry["release_skip_reason"]


def test_pangaea_roelfsema_lists_series_plus_extra_dataset_and_checks_licence_per_child() -> None:
    spec = _spec("pangaea-roelfsema-pool")
    assert spec.adapter == "pangaea-series"
    assert spec.params["doi"].endswith("877578") and spec.params["also"] == ["953063"]
    assert spec.params["auth"] == "token", "token is read from the env/file, never from the spec"
    assert "token" not in yaml.safe_load((SPECS / "pangaea-roelfsema-pool.yaml").read_text()).get(
        "harvest", {}
    )
    assert set(spec.params["pool"]["allowed_licences"]) == {"CC-BY-3.0", "CC-BY-4.0", "CC0-1.0"}
    assert spec.harvest["route"] == "documented-api"


def test_belize_reads_zip_central_directories_and_splits_by_camera() -> None:
    spec = _spec("belize-deac-pool")
    assert spec.adapter == "dataverse" and spec.params["remote_zip"] is True
    assert spec.params["doi"] == "doi:10.7910/DVN/5IOMOW"
    assert "dvn-cloud-iqss.s3.amazonaws.com" in spec.harvest["policy_hosts"]
    assert "camera" in spec.params["pool"]["split_group"]


def test_cli_ingest_source_offers_every_pool_adapter() -> None:
    import argparse

    from marinedata.cli_ingest_source import add_ingest_source_subparser

    root = argparse.ArgumentParser()
    add_ingest_source_subparser(root.add_subparsers(dest="command"))
    for adapter in ("zenodo-records", "pangaea", "pangaea-series", "dataverse"):
        ns = root.parse_args(["ingest-source", adapter, "spec.yaml"])
        assert ns.adapter == adapter


def test_curation_seatizen_profile_points_at_the_pool_view() -> None:
    from marinedata.curate.config import load_curation_config

    assert load_curation_config(None).profile("seatizen").source_id == "seatizen-sessions"

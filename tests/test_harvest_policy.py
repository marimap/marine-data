"""T2: harvest policy (robots / Content-Signal / TDMRep / headers) and refusal. Offline only."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from marinedata.adapters import RemoteItem, _http
from marinedata.harvest import robots as rb
from marinedata.harvest.cli import run_policy
from marinedata.harvest.config import load_config, validate_spec_block
from marinedata.harvest.enforce import install_for_spec
from marinedata.harvest.policy import (
    ALLOWED,
    RESERVED,
    UNKNOWN,
    FetchResult,
    HarvestRefused,
    PolicyMissing,
    decide,
    evaluate_host,
    load_rows,
    observe_headers,
    refusals_for,
    save_rows,
)

FX = Path(__file__).parent / "fixtures" / "harvest"
CFG = load_config()
NOW = "2026-11-12T00:00:00Z"


def fx(name: str) -> bytes:
    return (FX / name).read_bytes()


def fake(robots=None, tdmrep=None, *, robots_status=200, tdm_status=None, headers=None):
    """Fetcher over fixtures; ``robots=None`` -> 404, an Exception -> raised."""

    def fetch(url: str) -> FetchResult:
        if url.endswith("/robots.txt"):
            if isinstance(robots, Exception):
                raise robots
            if robots is None:
                return FetchResult(404)
            return FetchResult(robots_status, dict(headers or {}), fx(robots))
        if isinstance(tdmrep, Exception):
            raise tdmrep
        if tdmrep is None:
            return FetchResult(tdm_status or 404)
        return FetchResult(tdm_status or 200, {}, fx(tdmrep))

    return fetch


def test_robots_ua_group_beats_star() -> None:
    robots = rb.parse_robots(fx("robots_ua_specific.txt").decode())
    g = rb.match_group(robots, CFG.ua_token)
    assert g is not None and g.agents == ("marinedata",) and g.crawl_delay == 10.0
    assert rb.path_allowed(g, "/data/x.jpg")
    assert not rb.path_allowed(g, "/private/x")
    assert rb.path_allowed(g, "/private/open/x")  # longer Allow wins


def test_robots_star_fallback_and_blanket_disallow_is_reserved() -> None:
    row = evaluate_host("a.example", fake("robots_ua_specific.txt"), CFG, now=NOW)
    assert row.ua_group == ("marinedata",) and row.verdict == ALLOWED
    star = rb.parse_robots("User-agent: *\nDisallow: /\n")
    assert rb.match_group(star, "marinedata").agents == ("*",)


def test_named_ai_crawler_disallow_is_reserved() -> None:
    row = evaluate_host("ai.example", fake("robots_ai_named.txt"), CFG, now=NOW)
    assert row.verdict == RESERVED
    assert row.ai_crawler_blocks == ("ccbot", "gptbot")
    assert row.disallow == ("/tmp/",)  # our own (*) group is open for the data paths


def test_content_signal_inat_value() -> None:
    assert rb.parse_content_signal("search=yes,ai-train=no,use=reference") == {
        "search": "yes",
        "ai-train": "no",
        "use": "reference",
    }
    row = evaluate_host("inat.example", fake("robots_inat.txt"), CFG, now=NOW)
    assert row.verdict == RESERVED and row.crawl_delay == 2.0
    assert row.content_signal["ai-train"] == "no"
    assert any("ai-train=no" in r for r in row.reasons)


def test_open_host_allowed_and_crawl_delay_recorded() -> None:
    row = evaluate_host("open.example", fake("robots_open.txt", "tdmrep_open.json"), CFG, now=NOW)
    assert row.verdict == ALLOWED and row.crawl_delay == 5.0 and row.tdmrep_reserved is False
    assert len(row.robots_sha256 or "") == 64


def test_no_robots_and_no_tdmrep_is_allowed() -> None:
    assert evaluate_host("bare.example", fake(), CFG, now=NOW).verdict == ALLOWED


def test_tdmrep_reserved_and_not() -> None:
    row = evaluate_host("t.example", fake("robots_open.txt", "tdmrep_reserved.json"), CFG, now=NOW)
    assert row.verdict == RESERVED and row.tdmrep_reserved is True
    assert row.tdmrep_policy == "https://example.org/policy.json"
    assert rb.parse_tdmrep(fx("tdmrep_open.json").decode()) == (False, None)


def test_response_headers_reserve() -> None:
    hdr = {"tdm-reservation": "1", "x-robots-tag": "noai, noimageai"}
    row = evaluate_host("h.example", fake("robots_open.txt", headers=hdr), CFG, now=NOW)
    assert row.verdict == RESERVED and row.tdm_reservation_header == "1"
    assert any("X-Robots-Tag" in r for r in row.reasons)
    clean = evaluate_host("h2.example", fake("robots_open.txt"), CFG, now=NOW)
    seen = observe_headers(clean, {"X-Robots-Tag": "noai"}, CFG)  # first item fetch
    assert clean.verdict == ALLOWED and seen.verdict == RESERVED


@pytest.mark.parametrize(
    "kw",
    [
        {"robots": OSError("boom")},
        {"robots": "robots_open.txt", "robots_status": 503},
        {"robots": "robots_open.txt", "tdmrep": TimeoutError("slow")},
        {"robots": "robots_open.txt", "tdmrep": "tdmrep_open.json", "tdm_status": 500},
    ],
)
def test_fetch_failure_is_unknown_never_allowed(kw) -> None:
    row = evaluate_host("x.example", fake(**kw), CFG, now=NOW)
    assert row.verdict == UNKNOWN and row.reasons


def test_t4_refused_on_unknown_and_reserved_but_not_allowed() -> None:
    rows = {
        "ok": evaluate_host("ok", fake("robots_open.txt"), CFG, now=NOW),
        "res": evaluate_host("res", fake("robots_inat.txt"), CFG, now=NOW),
        "unk": evaluate_host("unk", fake(OSError("x")), CFG, now=NOW),
    }
    assert decide(rows["ok"], "T4_TDM_ONLY", CFG) is None
    assert decide(rows["res"], "T4_TDM_ONLY", CFG).verdict == RESERVED
    assert decide(rows["unk"], "T4_TDM_ONLY", CFG).verdict == UNKNOWN
    assert decide(rows["unk"], "licensed", CFG) is None  # licensed + unknown: recorded, not refused


def test_d8_blocks_cc_on_reserved_host_and_is_configurable() -> None:
    res = evaluate_host("res", fake("robots_inat.txt"), CFG, now=NOW)
    assert decide(res, "T1_PERMISSIVE", CFG).reason.startswith("D8")
    off = load_config().__class__(**{**CFG.__dict__, "d8_block_licensed_on_reserved": False})
    assert decide(res, "T1_PERMISSIVE", off) is None


def test_refusals_for_raises_without_row_and_roundtrips(tmp_path: Path) -> None:
    row = evaluate_host("res", fake("robots_inat.txt"), CFG, now=NOW)
    p = tmp_path / "harvest-policy.json"
    save_rows(p, [row])
    rows = load_rows(p)
    assert rows["res"] == row
    with pytest.raises(PolicyMissing):
        refusals_for(["res", "nope"], rows, "T4_TDM_ONLY", CFG)
    assert [r.host for r in refusals_for(["res"], rows, "T4_TDM_ONLY", CFG)] == ["res"]


def _spec(**harvest):
    return SimpleNamespace(id="s", access_class="open", harvest=harvest)


ITEMS = [RemoteItem(key="a.jpg", url="https://img.example/a.jpg")]


@pytest.fixture(autouse=True)
def _clear_hooks():
    yield
    _http.set_harvest_hooks(None, None)


def test_ingest_raises_without_policy_row(tmp_path: Path) -> None:
    with pytest.raises(PolicyMissing, match=r"img\.example"):
        install_for_spec(_spec(rate_limit_rps=1.0), tmp_path, ITEMS)
    install_for_spec(_spec(rate_limit_rps=1.0), tmp_path, ITEMS, dry_run=True)


def test_ingest_without_harvest_block_is_unchanged(tmp_path: Path) -> None:
    install_for_spec(SimpleNamespace(id="s", access_class="open", harvest={}), tmp_path, ITEMS)
    assert _http._HARVEST_GUARD is None and _http._HARVEST_LIMITER is None


def test_ingest_refuses_reserved_host_and_records_row(tmp_path: Path) -> None:
    save_rows(
        tmp_path / "harvest-policy.json",
        [evaluate_host("img.example", fake("robots_inat.txt"), CFG)],
    )
    with pytest.raises(HarvestRefused) as ei:
        install_for_spec(_spec(tier="T4_TDM_ONLY"), tmp_path, ITEMS)
    assert ei.value.refusals[0].host == "img.example"
    assert "ai-train=no" in (tmp_path / "harvest-refusals.json").read_text()


def test_ingest_allowed_host_installs_hooks_with_crawl_delay(tmp_path: Path) -> None:
    save_rows(
        tmp_path / "harvest-policy.json",
        [evaluate_host("img.example", fake("robots_open.txt"), CFG)],
    )
    install_for_spec(_spec(rate_limit_rps=2.0), tmp_path, ITEMS)
    assert _http._HARVEST_LIMITER.rate_for("img.example") == pytest.approx(
        0.2
    )  # Crawl-delay 5 wins
    _http._HARVEST_GUARD("img.example")
    with pytest.raises(PolicyMissing):
        _http._HARVEST_GUARD("other.example")


def test_spec_block_validation_and_cli(tmp_path: Path, capsys) -> None:
    assert validate_spec_block({"rate_limit_rps": 1.0, "policy_hosts": ["zenodo.org"]}) == []
    assert len(validate_spec_block({"bogus": 1, "rate_limit_rps": 0})) == 2
    spec = tmp_path / "s.yaml"
    spec.write_text(
        yaml.safe_dump(
            {
                "id": "s",
                "adapter": "http",
                "params": {"base_url": "https://a.example/x"},
                "license": "CC-BY-4.0",
                "attribution": "a",
                "harvest": {"policy_hosts": ["b.example"]},
            }
        )
    )
    out = tmp_path / "p.json"
    args = SimpleNamespace(target=str(spec), out=str(out))
    assert run_policy(args, fake("robots_open.txt")) == 0
    assert set(load_rows(out)) == {"a.example", "b.example"}
    assert (
        run_policy(SimpleNamespace(target="inat.example", out=None), fake("robots_inat.txt")) == 1
    )
    assert "reserved" in capsys.readouterr().out

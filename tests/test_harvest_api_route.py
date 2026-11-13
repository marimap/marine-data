"""r2a (D11): the documented-api harvest route and the pool gate's acceptance of allowed-api."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from test_gates_pool import CFG as POOL_CFG
from test_gates_pool import _inputs, _rows
from test_harvest_policy import fake

from marinedata.gates.pool import run_pool_gate
from marinedata.gates.pool_config import load_pool_config
from marinedata.harvest.api_route import ApiRoute, route_from_harvest
from marinedata.harvest.cli import format_row, run_policy
from marinedata.harvest.config import load_config, validate_spec_block
from marinedata.harvest.policy import (
    ALLOWED,
    ALLOWED_API,
    RESERVED,
    UNKNOWN,
    FetchResult,
    PolicyRow,
    decide,
    evaluate_host,
    load_rows,
    save_rows,
)

CFG = load_config()
NOW = "2026-11-13T00:00:00Z"
EVIDENCE = "https://guides.example.org/api"
ROUTE = ApiRoute(frozenset({"api.example.org"}), EVIDENCE)


def test_robots_disallow_on_api_host_is_allowed_api_with_evidence():
    row = evaluate_host("api.example.org", fake("robots_disallow_all.txt"), CFG, now=NOW, api=ROUTE)
    assert row.verdict == ALLOWED_API
    assert row.route == "documented-api" and row.evidence_url == EVIDENCE
    assert any("Disallow /" in n for n in row.notes) and row.reasons == ()


def test_same_host_without_route_stays_reserved():
    row = evaluate_host("api.example.org", fake("robots_disallow_all.txt"), CFG, now=NOW)
    assert row.verdict == RESERVED and row.route is None


def test_non_api_host_keeps_normal_rules_even_with_a_route_declared():
    row = evaluate_host("other.example.org", fake("robots_disallow_all.txt"), CFG, api=ROUTE)
    assert row.verdict == RESERVED and row.evidence_url is None


@pytest.mark.parametrize("status", [202, 403, 500])
def test_unreadable_robots_and_tdmrep_on_api_host_is_allowed_api(status):
    fetch = fake(None, None, robots_status=status)

    def waf(url: str) -> FetchResult:
        return FetchResult(status)

    row = evaluate_host("api.example.org", waf, CFG, now=NOW, api=ROUTE)
    assert row.verdict == ALLOWED_API and len(row.notes) >= 2
    assert evaluate_host("api.example.org", waf, CFG, now=NOW).verdict == UNKNOWN
    assert fetch  # the 404 fake is the clean case below


def test_fetch_exception_on_api_host_is_allowed_api_not_unknown():
    row = evaluate_host("api.example.org", fake(OSError("boom"), OSError("boom")), CFG, api=ROUTE)
    assert row.verdict == ALLOWED_API


def test_reservation_signals_still_reserve_on_api_host():
    signal = evaluate_host(
        "api.example.org", fake("robots_disallow_all_signal.txt"), CFG, api=ROUTE
    )
    assert signal.verdict == RESERVED and "ai-train=no" in " ".join(signal.reasons)
    ai = evaluate_host("api.example.org", fake("robots_ai_named.txt"), CFG, api=ROUTE)
    assert ai.verdict == RESERVED
    tdm = evaluate_host(
        "api.example.org", fake("robots_disallow_all.txt", "tdmrep_reserved.json"), CFG, api=ROUTE
    )
    assert tdm.verdict == RESERVED and any("TDMRep" in r for r in tdm.reasons)


def test_reserved_header_on_landing_page_still_reserves_on_api_host():
    base = fake("robots_disallow_all.txt")

    def fetch(url: str) -> FetchResult:
        if url == "https://api.example.org/":
            return FetchResult(200, {"tdm-reservation": "1"}, b"<html></html>")
        return base(url)

    assert evaluate_host("api.example.org", fetch, CFG, api=ROUTE).verdict == RESERVED


def test_clean_api_host_is_plain_allowed():
    row = evaluate_host(
        "api.example.org", fake("robots_open.txt", "tdmrep_open.json"), CFG, api=ROUTE
    )
    assert row.verdict == ALLOWED and row.route == "documented-api"


def test_decide_and_roundtrip(tmp_path: Path):
    row = evaluate_host("api.example.org", fake("robots_disallow_all.txt"), CFG, api=ROUTE)
    assert decide(row, "licensed", CFG) is None  # D8 only blocks reserved hosts
    assert decide(row, "T4_TDM_ONLY", CFG) is not None  # T4 never rides the API route
    save_rows(tmp_path / "p.json", [row])
    back = load_rows(tmp_path / "p.json")["api.example.org"]
    assert back == row and isinstance(back.notes, tuple)
    old = {"host": "h", "fetched_at": "t", "verdict": "allowed"}  # a pre-D11 row still loads
    assert PolicyRow.from_dict(old).route is None


def test_route_block_validation():
    ok = {"route": "documented-api", "api_hosts": ["A.example.org"], "evidence_url": EVIDENCE}
    assert route_from_harvest(ok).covers("a.example.org")
    assert route_from_harvest({"tier": "licensed"}) is None
    assert validate_spec_block(ok) == []
    for bad in (
        {**ok, "route": "scrape"},
        {**ok, "api_hosts": []},
        {**ok, "evidence_url": "docs"},
        {**ok, "rate_limit_rps": 5},
    ):
        assert validate_spec_block(bad), bad


def test_cli_route_flags_print_evidence_and_exit_zero(capsys):
    args = SimpleNamespace(
        target="api.example.org", out=None, route="documented-api", evidence_url=EVIDENCE
    )
    assert run_policy(args, fake("robots_disallow_all.txt")) == 0
    out = capsys.readouterr().out
    assert "allowed-api" in out and f"evidence={EVIDENCE}" in out
    plain = SimpleNamespace(target="api.example.org", out=None, route=None, evidence_url=None)
    assert run_policy(plain, fake("robots_disallow_all.txt")) == 1
    assert format_row(evaluate_host("x", fake("robots_open.txt"), CFG)).startswith("x\tallowed")


def test_pool_gate_accepts_allowed_api_and_lists_the_hosts():
    rows = _rows()
    result = run_pool_gate(
        rows, _inputs(rows, policy={"media.example.org": "allowed-api"}), POOL_CFG
    )
    assert result.passed, result.failures
    assert result.counts["api_route_hosts"] == ["media.example.org"]
    plain = run_pool_gate(rows, _inputs(rows), POOL_CFG)
    assert plain.counts["api_route_hosts"] == []


def test_pool_gate_still_rejects_reserved_and_unknown_verdicts():
    rows = _rows()
    for verdict in ("reserved", "unknown"):
        result = run_pool_gate(rows, _inputs(rows, policy={"media.example.org": verdict}), POOL_CFG)
        assert not result.passed and result.failures[0].startswith("P2")


def test_pool_yaml_accepts_allowed_api():
    assert "allowed-api" in load_pool_config().policy_ok_verdicts

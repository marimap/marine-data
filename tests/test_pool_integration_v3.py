"""v3 integration: shared held-out key normaliser, pool ivf default, global thinning default."""

from __future__ import annotations

import json

from marinedata.curate.config import ThinConfig
from marinedata.dedup.groups import normalise_group_key
from marinedata.gates.pool import row_keys
from marinedata.gates.pool_config import PoolConfig, load_pool_config
from marinedata.gates.pool_load import load_inputs


def test_normaliser_casefolds_and_drops_platform_index_on_session_keys():
    assert normalise_group_key("session:20210617_ATF-Europa_KITE-01") == (
        "session:20210617_atf-europa_kite"
    )
    assert normalise_group_key("seatizen-session/20210617_ATF-Europa_ASV-00") == (
        "seatizen-session/20210617_atf-europa_asv"
    )
    # non-session keys are only casefolded; their trailing -NN is meaningful
    assert normalise_group_key("site:src/Reef-12") == "site:src/reef-12"


def test_pool_gate_row_keys_use_the_shared_normaliser():
    row = {"group_keys": ["session:20210617_ATF-Europa_KITE-01"]}
    assert row_keys(row) == [normalise_group_key("session:20210617_atf-europa_kite")]


def test_thin_default_is_global():
    assert ThinConfig().scope == "global"


def test_pool_yaml_defaults_to_ivf(tmp_path):
    assert load_pool_config().ann_backend == "ivf"
    assert PoolConfig().ann_backend == "ivf"
    (tmp_path / "pool-context.json").write_text(json.dumps({}))
    assert load_inputs(tmp_path).ann.backend == "ivf"

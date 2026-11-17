"""``declare_sources_config``: the local release dir lists the extend-mode ``sources`` config."""

import json

from marinedata.pool_sources_table import declare_sources_config

CARD = (
    "---\nconfigs:\n- config_name: pretrain-pool\n  data_files:\n  - split: train\n"
    "    path: data/pretrain-pool/train-*.parquet\ndataset_info:\n- config_name: pretrain-pool\n"
    "  splits:\n  - name: train\n    num_examples: 5\n---\n# body\n"
)


def test_declares_once(tmp_path):
    (tmp_path / "RELEASE.json").write_text(json.dumps({"configs": {"pretrain-pool": {"train": 5}}}))
    (tmp_path / "README.md").write_text(CARD)
    declare_sources_config(tmp_path, 5)
    declare_sources_config(tmp_path, 5)
    rel = json.loads((tmp_path / "RELEASE.json").read_text())
    assert rel["configs"]["sources"] == {"train": 5}
    assert rel["unlabelled_configs"]["sources"]["labels"] == "none"
    card = (tmp_path / "README.md").read_text()
    assert card.count("config_name: sources") == 2
    assert "path: data/sources/train-*.parquet" in card
    assert card.endswith("---\n# body\n")

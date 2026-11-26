from pathlib import Path

import pytest

from virtual_standard_cpet.config import load_config


@pytest.mark.parametrize(("file", "mode"), [("direct", "direct_tcn"), ("ode", "ode")])
def test_recommended_config(file, mode):
    config = load_config(Path(__file__).resolve().parents[1] / "configs" / f"{file}.yaml")
    assert config.model.generator_mode == mode
    assert config.data.internal_only
    assert not config.data.internal_h5
    assert not config.data.external_h5
    assert config.training.fixed_selection_dir is None
    assert config.training.transport_replay_dir is None

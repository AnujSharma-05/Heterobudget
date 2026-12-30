from pathlib import Path

import pytest

from heterobudget.config import deep_merge, load_config, load_yaml


ROOT = Path(__file__).resolve().parents[1]


def test_experiment_config_merges_with_defaults():
    merged = load_config(
        ROOT / "configs" / "experiments" / "baseline.yaml",
        ROOT / "configs" / "default.yaml",
    )
    assert merged["training"]["max_epochs"] == 500
    assert merged["model"]["num_layers"] == 4
    assert merged["experiment"]["datasets"] == ["Roman-Empire", "Amazon-Ratings", "Minesweeper"]
    assert len(merged["experiment"]["tuning_trials"]) == 2


def test_split_lists_override_all_splits_default():
    merged = load_config(
        ROOT / "configs" / "experiments" / "baseline.yaml",
        ROOT / "configs" / "default.yaml",
    )
    merged = deep_merge(merged, {"experiment": {"splits": [0, 2]}})
    assert merged["experiment"]["splits"] == [0, 2]


def test_unknown_config_keys_are_rejected():
    defaults = load_yaml(ROOT / "configs" / "default.yaml")
    with pytest.raises(ValueError, match="Unknown key"):
        deep_merge(defaults, {"training": {"learning_rate": 0.01, "learing_rate": 0.02}})


def test_unknown_nested_trial_keys_are_rejected():
    defaults = load_yaml(ROOT / "configs" / "default.yaml")
    with pytest.raises(ValueError, match="Unknown key"):
        deep_merge(defaults, {
            "experiment": {
                "tuning_trials": [{
                    "name": "bad",
                    "learning_rate": 0.01,
                    "weight_decay": 0.0,
                    "dropout": 0.2,
                    "test_metric": "accuracy",
                }]
            }
        })


def test_all_checked_in_experiment_configs_validate():
    defaults = ROOT / "configs" / "default.yaml"
    for path in (ROOT / "configs" / "experiments").glob("*.yaml"):
        config = load_config(path, defaults)
        assert config["experiment"]["kind"] in {"baseline", "parameter_matched", "ablation"}

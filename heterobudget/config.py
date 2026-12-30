from pathlib import Path
from typing import Any

import yaml


def load_yaml(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        value = yaml.safe_load(handle) or {}
    if not isinstance(value, dict):
        raise TypeError(f"Configuration root must be a mapping: {path}")
    return value


def _merge_value(default: Any, override: Any, path: str) -> Any:
    if path == "experiment.splits":
        if override == "all" or isinstance(override, list):
            return override
        raise TypeError("'experiment.splits' must be 'all' or a list")

    if isinstance(default, dict):
        if not isinstance(override, dict):
            raise TypeError(f"'{path}' must be a mapping")
        return deep_merge(default, override, path)

    if isinstance(default, list):
        if not isinstance(override, list):
            raise TypeError(f"'{path}' must be a list")
        if default and isinstance(default[0], dict):
            return [
                deep_merge(default[0], item, f"{path}[{index}]")
                for index, item in enumerate(override)
            ]
        return override

    expected_type = type(default)
    if expected_type is float and isinstance(override, (int, float)) and not isinstance(override, bool):
        return float(override)
    if expected_type is int and isinstance(override, int) and not isinstance(override, bool):
        return override
    if not isinstance(override, expected_type):
        raise TypeError(f"'{path}' must have type {expected_type.__name__}")
    return override


def deep_merge(
    base: dict[str, Any],
    override: dict[str, Any],
    path: str = "",
) -> dict[str, Any]:
    unknown = sorted(set(override) - set(base))
    if unknown:
        location = path or "configuration"
        raise ValueError(f"Unknown key(s) in {location}: {', '.join(unknown)}")

    merged = dict(base)
    for key, value in override.items():
        key_path = f"{path}.{key}" if path else key
        merged[key] = _merge_value(merged[key], value, key_path)
    return merged


def load_config(
    experiment_path: str | Path | None,
    defaults_path: str | Path,
) -> dict[str, Any]:
    defaults = load_yaml(defaults_path)
    overrides = load_yaml(experiment_path) if experiment_path is not None else {}
    config = deep_merge(defaults, overrides)
    validate_config(config)
    return config


def validate_config(config: dict[str, Any]) -> None:
    training = config["training"]
    if training["max_epochs"] < 1 or training["patience"] < 1:
        raise ValueError("training.max_epochs and training.patience must be positive")
    if training["learning_rate"] <= 0 or training["weight_decay"] < 0:
        raise ValueError("learning rate must be positive and weight decay non-negative")
    if not 0 <= training["dropout"] < 1:
        raise ValueError("training.dropout must be in [0, 1)")

    model = config["model"]
    if model["hidden_channels"] < 1 or model["num_layers"] < 1:
        raise ValueError("model.hidden_channels and model.num_layers must be positive")
    if model["activation"] != "relu":
        raise ValueError("Only relu activation is currently implemented")

    experiment = config["experiment"]
    if experiment["kind"] not in {"baseline", "parameter_matched", "ablation"}:
        raise ValueError(f"Unknown experiment.kind: {experiment['kind']}")
    supported_datasets = {
        "Roman-Empire",
        "Amazon-Ratings",
        "Minesweeper",
        "Tolokers",
        "Questions",
        "Cora",
    }
    supported_models = {
        "mlp",
        "gcn",
        "residual_gcn",
        "graphsage",
        "untied_resgcn",
        "weight_tied_resgcn",
    }
    unknown_datasets = sorted(set(experiment["datasets"]) - supported_datasets)
    unknown_models = sorted(set(experiment["models"]) - supported_models)
    if unknown_datasets:
        raise ValueError(f"Unknown dataset(s): {', '.join(unknown_datasets)}")
    if unknown_models:
        raise ValueError(f"Unknown model(s): {', '.join(unknown_models)}")
    splits = experiment["splits"]
    if splits != "all" and (
        not isinstance(splits, list)
        or any(not isinstance(split, int) or isinstance(split, bool) or split < 0 for split in splits)
    ):
        raise ValueError("experiment.splits must be 'all' or a list of non-negative integers")
    if any(not isinstance(seed, int) or isinstance(seed, bool) for seed in experiment["seeds"]):
        raise ValueError("experiment.seeds must contain integers")
    if not experiment["depths"] or any(depth < 1 for depth in experiment["depths"]):
        raise ValueError("experiment.depths must contain positive integers")
    if not 0 < experiment["parameter_match_tolerance"] < 1:
        raise ValueError("experiment.parameter_match_tolerance must be between 0 and 1")
    if experiment["width_min"] < 1 or experiment["width_max"] < experiment["width_min"]:
        raise ValueError("Invalid parameter-matching width range")
    if not experiment["datasets"] or not experiment["models"] or not experiment["seeds"]:
        raise ValueError("experiment.datasets, models, and seeds must be non-empty")
    if not experiment["tuning_trials"]:
        raise ValueError("At least one validation-only tuning trial is required")
    if len({trial["name"] for trial in experiment["tuning_trials"]}) != len(experiment["tuning_trials"]):
        raise ValueError("Tuning trial names must be unique")
    for index, trial in enumerate(experiment["tuning_trials"]):
        if not trial["name"]:
            raise ValueError(f"experiment.tuning_trials[{index}].name must be non-empty")
        if trial["learning_rate"] <= 0 or trial["weight_decay"] < 0:
            raise ValueError(f"Invalid optimizer settings in tuning trial {trial['name']}")
        if not 0 <= trial["dropout"] < 1:
            raise ValueError(f"Invalid dropout in tuning trial {trial['name']}")
    variant_names = [variant["name"] for variant in experiment["ablation_variants"]]
    if len(variant_names) != len(set(variant_names)):
        raise ValueError("Ablation variant names must be unique")
    for variant in experiment["ablation_variants"]:
        if variant["model"] not in {"weight_tied_resgcn", "untied_resgcn"}:
            raise ValueError(f"Unsupported ablation model: {variant['model']}")
        if variant["num_layers"] < 1 or variant["hidden_channels"] < 1:
            raise ValueError(f"Invalid model size in ablation {variant['name']}")

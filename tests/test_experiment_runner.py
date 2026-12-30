import json
from pathlib import Path

import pytest
import torch
from torch_geometric.data import Data

from heterobudget.config import load_config, validate_config
from heterobudget.experiments import runner


ROOT = Path(__file__).resolve().parents[1]


def _small_config(tmp_path: Path) -> dict:
    config = load_config(None, ROOT / "configs" / "default.yaml")
    config["training"].update({"max_epochs": 2, "patience": 1})
    config["model"].update({"hidden_channels": 4, "dropout": 0.0})
    config["experiment"].update({
        "datasets": ["Roman-Empire"],
        "models": ["mlp"],
        "splits": [0],
        "seeds": [1],
        "depths": [1],
        "tuning_trials": [{
            "name": "smoke",
            "learning_rate": 0.01,
            "weight_decay": 0.0,
            "dropout": 0.0,
        }],
        "output_dir": str(tmp_path / "raw"),
        "checkpoint_dir": str(tmp_path / "checkpoints"),
        "resume": True,
    })
    validate_config(config)
    return config


def _small_data() -> Data:
    return Data(
        x=torch.tensor([
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 1.0],
            [0.0, 1.0, 1.0],
            [1.0, 1.0, 1.0],
            [0.5, 0.5, 0.5],
        ]),
        edge_index=torch.tensor([[0, 1], [1, 0]], dtype=torch.long),
        y=torch.tensor([0, 1, 0, 1, 0, 1, 0, 1]),
        train_mask=torch.tensor([1, 1, 1, 1, 0, 0, 0, 0], dtype=torch.bool),
        val_mask=torch.tensor([0, 0, 0, 0, 1, 1, 0, 0], dtype=torch.bool),
        test_mask=torch.tensor([0, 0, 0, 0, 0, 0, 1, 1], dtype=torch.bool),
    )


def test_experiment_records_actual_split_count_and_resume_skips_test(monkeypatch, tmp_path):
    data = _small_data()
    monkeypatch.setattr(
        runner,
        "load_dataset",
        lambda *_args, **_kwargs: (data.clone(), {}, 1),
    )
    test_evaluations = []
    evaluate = runner.evaluate_test

    def count_evaluation(*args, **kwargs):
        test_evaluations.append(1)
        return evaluate(*args, **kwargs)

    monkeypatch.setattr(runner, "evaluate_test", count_evaluation)
    config = _small_config(tmp_path)

    assert runner.run_experiment(config, device_name="cpu") == 0
    records_path = tmp_path / "raw" / "runs.jsonl"
    records = [json.loads(line) for line in records_path.read_text(encoding="utf-8").splitlines()]
    assert len(records) == 1
    assert records[0]["status"] == "success"
    assert records[0]["num_splits"] == 1
    assert records[0]["num_parameters"] > 0
    assert records[0]["tuning_trial_count"] == 1
    assert len(test_evaluations) == 1

    assert runner.run_experiment(config, device_name="cpu") == 0
    assert len(records_path.read_text(encoding="utf-8").splitlines()) == 1
    assert len(test_evaluations) == 1

    config["training"]["max_epochs"] = 3
    assert runner.run_experiment(config, device_name="cpu") == 0
    records = [json.loads(line) for line in records_path.read_text(encoding="utf-8").splitlines()]
    assert len(records) == 2
    assert records[0]["run_key"] != records[1]["run_key"]
    assert len(test_evaluations) == 2


def test_experiment_logs_trial_traceback_and_failure(monkeypatch, tmp_path):
    data = _small_data()
    monkeypatch.setattr(
        runner,
        "load_dataset",
        lambda *_args, **_kwargs: (data.clone(), {}, 1),
    )

    fit_calls = []

    def fail_fit(*_args, **_kwargs):
        fit_calls.append(1)
        raise ValueError("deliberate test failure")

    monkeypatch.setattr(runner, "fit_model", fail_fit)
    config = _small_config(tmp_path)

    assert runner.run_experiment(config, device_name="cpu") == 1
    assert runner.run_experiment(config, device_name="cpu") == 1
    records = [
        json.loads(line)
        for line in (tmp_path / "raw" / "runs.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    trials = [
        json.loads(line)
        for line in (tmp_path / "raw" / "trials.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(records) == 2
    assert all(record["status"] == "failed" for record in records)
    assert all("ValueError: deliberate test failure" in record["traceback"] for record in records)
    assert len(trials) == 2
    assert all(trial["status"] == "failed" for trial in trials)
    assert all("Traceback" in trial["traceback"] for trial in trials)
    assert len(fit_calls) == 2


def test_parameter_matched_jobs_reject_candidates_outside_tolerance():
    config = load_config(
        ROOT / "configs" / "experiments" / "parameter_budget.yaml",
        ROOT / "configs" / "default.yaml",
    )
    config["experiment"].update({
        "datasets": ["Roman-Empire"],
        "depths": [4],
        "width_min": 8,
        "width_max": 8,
        "parameter_match_tolerance": 0.01,
    })

    with pytest.raises(RuntimeError, match="No parameter-matched pair within"):
        runner._job_descriptors(config, "Roman-Empire", 300, 18)

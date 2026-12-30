import hashlib
import json
import platform
import sys
import traceback
import uuid
from pathlib import Path
from typing import Any

import torch
import torch_geometric

from heterobudget.data.loader import HETEROPHILY_DATASETS, load_dataset
from heterobudget.evaluation.parameter_count import count_trainable_parameters
from heterobudget.evaluation.parameter_matching import find_parameter_matched_pair
from heterobudget.experiments.run_baselines import build_model, unique_model_names
from heterobudget.training.seed import seed_everything
from heterobudget.training.trainer import evaluate_test, fit_model
from heterobudget.utils.paths import PROJECT_ROOT, ensure_dir


DATASET_TASKS = {
    "Roman-Empire": "accuracy",
    "Amazon-Ratings": "accuracy",
    "Minesweeper": "roc_auc",
    "Tolokers": "roc_auc",
    "Questions": "roc_auc",
    "Cora": "accuracy",
}


def _digest(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _resolve_path(path: str | Path) -> Path:
    result = Path(path)
    return result if result.is_absolute() else PROJECT_ROOT / result


def _append_jsonl(path: Path, record: dict[str, Any]) -> None:
    ensure_dir(path.parent)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, sort_keys=True, default=str) + "\n")
        handle.flush()


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    records = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {path}:{line_number}: {exc}") from exc
    return records


def _environment(device: torch.device) -> dict[str, str]:
    return {
        "device": str(device),
        "python_version": sys.version.split()[0],
        "torch_version": torch.__version__,
        "torch_geometric_version": torch_geometric.__version__,
        "platform": platform.platform(),
    }


def _model_config(base: dict[str, Any], job: dict[str, Any], trial: dict[str, Any]) -> dict[str, Any]:
    value = dict(base)
    value.update({
        "hidden_channels": job["hidden_channels"],
        "num_layers": job["num_layers"],
        "residual": job.get("residual", base["residual"]),
        "layer_norm": job.get("layer_norm", base["layer_norm"]),
        "dropout": trial["dropout"],
    })
    return value


def _job_descriptors(
    config: dict[str, Any],
    dataset_name: str,
    in_channels: int,
    num_classes: int,
) -> list[dict[str, Any]]:
    experiment = config["experiment"]
    base_model = config["model"]
    kind = experiment["kind"]
    jobs: list[dict[str, Any]] = []

    if kind == "baseline":
        for model_name in unique_model_names(experiment["models"]):
            for depth in experiment["depths"]:
                jobs.append({
                    "model": model_name,
                    "hidden_channels": base_model["hidden_channels"],
                    "num_layers": depth,
                    "residual": base_model["residual"],
                    "layer_norm": base_model["layer_norm"],
                })
        return jobs

    if kind == "ablation":
        for variant in experiment["ablation_variants"]:
            model_name = unique_model_names([variant["model"]])[0]
            jobs.append({
                "model": model_name,
                "variant": variant["name"],
                "hidden_channels": variant["hidden_channels"],
                "num_layers": variant["num_layers"],
                "residual": variant["residual"],
                "layer_norm": variant["layer_norm"],
            })
        return jobs

    if kind == "parameter_matched":
        models = set(unique_model_names(experiment["models"]))
        required = {"weight_tied_resgcn", "untied_resgcn"}
        if models != required:
            raise ValueError(
                "parameter_matched experiments must include exactly "
                "weight_tied_resgcn and untied_resgcn"
            )
        widths = range(experiment["width_min"], experiment["width_max"] + 1)
        for depth in experiment["depths"]:
            def tied_factory(width: int, layers: int) -> torch.nn.Module:
                model_config = dict(base_model, hidden_channels=width, num_layers=layers, dropout=config["training"]["dropout"])
                return build_model("weight_tied_resgcn", in_channels, num_classes, model_config)

            def untied_factory(width: int, layers: int) -> torch.nn.Module:
                model_config = dict(base_model, hidden_channels=width, num_layers=layers, dropout=config["training"]["dropout"])
                return build_model("untied_resgcn", in_channels, num_classes, model_config)

            pair = find_parameter_matched_pair(
                tied_factory,
                untied_factory,
                widths,
                tied_layers=depth,
                untied_layers=depth,
                tolerance=experiment["parameter_match_tolerance"],
            )
            if pair is None:
                raise RuntimeError(f"No candidate widths available for depth {depth}")
            pair_widths, pair_counts = pair
            if not pair_counts["within_tolerance"]:
                raise RuntimeError(
                    f"No parameter-matched pair within {experiment['parameter_match_tolerance']:.1%} "
                    f"at depth {depth}: widths={pair_widths}, counts="
                    f"{pair_counts['tied_parameters']}/{pair_counts['untied_parameters']}, "
                    f"difference={pair_counts['relative_difference']:.2%}"
                )
            pair_record = {
                "depth": depth,
                **pair_widths,
                **pair_counts,
            }
            pair_id = _digest({"dataset": dataset_name, **pair_record})
            for model_name, width_key in (
                ("weight_tied_resgcn", "tied_width"),
                ("untied_resgcn", "untied_width"),
            ):
                jobs.append({
                    "model": model_name,
                    "hidden_channels": pair_widths[width_key],
                    "num_layers": depth,
                    "residual": base_model["residual"],
                    "layer_norm": base_model["layer_norm"],
                    "parameter_pair_id": pair_id,
                    "parameter_pair": pair_record,
                })
        return jobs

    raise ValueError(f"Unsupported experiment kind: {kind}")


def _write_snapshot(path: Path, config: dict[str, Any], job: dict[str, Any], context: dict[str, Any]) -> None:
    ensure_dir(path.parent)
    payload = {"config": config, "job": job, "context": context}
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str), encoding="utf-8")


def _run_job(
    config: dict[str, Any],
    data,
    dataset_name: str,
    split_id: int,
    num_splits: int,
    seed: int,
    job: dict[str, Any],
    device: torch.device,
    output_dir: Path,
    checkpoint_dir: Path,
    environment: dict[str, str],
) -> tuple[str, bool]:
    training = config["training"]
    trials = config["experiment"]["tuning_trials"]
    context = {
        "dataset": dataset_name,
        "split_id": split_id,
        "seed": seed,
        "job": job,
        "model_defaults": config["model"],
        "training": training,
        "trials": trials,
        "environment": environment,
    }
    run_key = _digest(context)
    runs_path = output_dir / "runs.jsonl"
    trials_path = output_dir / "trials.jsonl"
    final_records = _read_jsonl(runs_path)
    if config["experiment"]["resume"] and any(
        record.get("run_key") == run_key and record.get("status") == "success"
        for record in final_records
    ):
        print(f"SKIP completed run {dataset_name} {job['model']} split={split_id} seed={seed}")
        return run_key, False

    checkpoint_dir = ensure_dir(checkpoint_dir)
    trial_records = _read_jsonl(trials_path)
    successful_trials = {
        record["trial_key"]: record
        for record in trial_records
        if record.get("status") == "success"
    }
    snapshot_path = output_dir / "config_snapshots" / f"{run_key}.json"
    _write_snapshot(snapshot_path, config, job, context)

    completed: list[tuple[dict[str, Any], dict[str, Any], Path]] = []
    failures: list[dict[str, Any]] = []
    for trial in trials:
        trial_key = _digest({"run_key": run_key, "trial": trial})
        checkpoint_path = checkpoint_dir / f"{trial_key}.pt"
        previous = successful_trials.get(trial_key)
        if (
            config["experiment"]["resume"]
            and previous is not None
            and checkpoint_path.exists()
        ):
            completed.append((trial, previous, checkpoint_path))
            continue

        model_config = _model_config(config["model"], job, trial)
        model = None
        try:
            seed_everything(seed)
            model = build_model(
                job["model"],
                int(data.num_node_features),
                int(data.y.max().item()) + 1,
                model_config,
            )
            num_parameters = count_trainable_parameters(model)
            fitted = fit_model(
                model,
                data,
                DATASET_TASKS[dataset_name],
                device,
                learning_rate=trial["learning_rate"],
                weight_decay=trial["weight_decay"],
                max_epochs=training["max_epochs"],
                patience=training["patience"],
            )
            state = {name: value.detach().cpu() for name, value in model.state_dict().items()}
            temporary_path = checkpoint_path.with_suffix(".pt.tmp")
            torch.save(state, temporary_path)
            temporary_path.replace(checkpoint_path)
            record = {
                "trial_key": trial_key,
                "run_key": run_key,
                "dataset": dataset_name,
                "model": job["model"],
                "variant": job.get("variant"),
                "split_id": split_id,
                "seed": seed,
                "trial": trial,
                "hidden_channels": job["hidden_channels"],
                "num_layers": job["num_layers"],
                "num_parameters": num_parameters,
                "best_epoch": fitted["best_epoch"],
                "val_metric": fitted["best_val_metric"],
                "train_seconds": fitted["train_seconds"],
                "epochs_run": fitted["epochs_run"],
                "peak_memory_mb": fitted["peak_memory_mb"],
                "parameter_pair_id": job.get("parameter_pair_id"),
                "parameter_pair": job.get("parameter_pair"),
                "status": "success",
                "config_snapshot": str(snapshot_path),
                **environment,
            }
            _append_jsonl(trials_path, record)
            completed.append((trial, record, checkpoint_path))
        except Exception as exc:
            failure = {
                "trial_key": trial_key,
                "run_key": run_key,
                "dataset": dataset_name,
                "model": job["model"],
                "variant": job.get("variant"),
                "split_id": split_id,
                "seed": seed,
                "trial": trial,
                "hidden_channels": job["hidden_channels"],
                "num_layers": job["num_layers"],
                "status": "failed",
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
                **environment,
            }
            _append_jsonl(trials_path, failure)
            failures.append(failure)

    if failures or len(completed) != len(trials):
        failure = {
            "run_id": str(uuid.uuid4()),
            "run_key": run_key,
            "dataset": dataset_name,
            "model": job["model"],
            "variant": job.get("variant"),
            "split_id": split_id,
            "seed": seed,
            "hidden_channels": job["hidden_channels"],
            "num_layers": job["num_layers"],
            "num_parameters": count_trainable_parameters(model) if model is not None else None,
            "status": "failed",
            "error": f"{len(failures)} of {len(trials)} tuning trial(s) failed",
            "traceback": "\n".join(item["traceback"] for item in failures),
            "failed_trial_names": [item["trial"]["name"] for item in failures],
            "config_snapshot": str(snapshot_path),
            **environment,
        }
        _append_jsonl(runs_path, failure)
        print(f"FAIL {dataset_name} {job['model']} split={split_id} seed={seed}: {failure['error']}")
        return run_key, True

    selected_trial, selected_record, selected_checkpoint = max(
        completed,
        key=lambda item: float(item[1]["val_metric"]),
    )
    selected_config = _model_config(config["model"], job, selected_trial)
    try:
        selected_model = build_model(
            job["model"],
            int(data.num_node_features),
            int(data.y.max().item()) + 1,
            selected_config,
        )
        state = torch.load(selected_checkpoint, map_location=device, weights_only=True)
        selected_model.load_state_dict(state)
        test_result = evaluate_test(selected_model, data, DATASET_TASKS[dataset_name], device)
    except Exception as exc:
        failure = {
            "run_id": str(uuid.uuid4()),
            "run_key": run_key,
            "dataset": dataset_name,
            "model": job["model"],
            "variant": job.get("variant"),
            "split_id": split_id,
            "seed": seed,
            "hidden_channels": job["hidden_channels"],
            "num_layers": job["num_layers"],
            "status": "failed",
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
            "selected_trial": selected_trial["name"],
            "config_snapshot": str(snapshot_path),
            **environment,
        }
        _append_jsonl(runs_path, failure)
        print(f"FAIL {dataset_name} {job['model']} split={split_id} seed={seed}: {failure['error']}")
        return run_key, True
    total_tuning_seconds = sum(float(record["train_seconds"]) for _, record, _ in completed)

    result = {
        "run_id": str(uuid.uuid4()),
        "run_key": run_key,
        "dataset": dataset_name,
        "task": DATASET_TASKS[dataset_name],
        "model": job["model"],
        "variant": job.get("variant"),
        "split_id": split_id,
        "num_splits": num_splits,
        "seed": seed,
        "hidden_channels": job["hidden_channels"],
        "num_layers": job["num_layers"],
        "residual": job["residual"],
        "layer_norm": job["layer_norm"],
        "num_parameters": selected_record["num_parameters"],
        "best_epoch": selected_record["best_epoch"],
        "best_val_metric": selected_record["val_metric"],
        "val_metric": selected_record["val_metric"],
        "selected_trial": selected_trial["name"],
        "tuning_trial_count": len(completed),
        "tuning_val_metrics": {record["trial"]["name"]: record["val_metric"] for _, record, _ in completed},
        "train_seconds": total_tuning_seconds,
        "selected_trial_train_seconds": selected_record["train_seconds"],
        "epochs_run": selected_record["epochs_run"],
        "peak_memory_mb": selected_record["peak_memory_mb"],
        "parameter_pair_id": job.get("parameter_pair_id"),
        "parameter_pair": job.get("parameter_pair"),
        **test_result,
        "status": "success",
        "config_snapshot": str(snapshot_path),
        "config": config,
        **environment,
    }
    _append_jsonl(runs_path, result)
    print(
        f"OK {dataset_name} {job['model']} split={split_id} seed={seed} "
        f"val={result['val_metric']:.4f} test={result['test_metric']}"
    )
    return run_key, False


def run_experiment(
    config: dict[str, Any],
    root_override: str | Path | None = None,
    device_name: str = "auto",
) -> int:
    if device_name.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    device = torch.device(
        "cuda" if device_name == "auto" and torch.cuda.is_available()
        else "cpu" if device_name == "auto"
        else device_name
    )
    environment = _environment(device)
    data_root = _resolve_path(root_override or config["data"]["root"])
    output_dir = _resolve_path(config["experiment"]["output_dir"])
    checkpoint_dir = _resolve_path(config["experiment"]["checkpoint_dir"])
    ensure_dir(output_dir)
    ensure_dir(checkpoint_dir)

    exit_code = 0
    for dataset_name in config["experiment"]["datasets"]:
        try:
            probe_data, _, num_splits = load_dataset(dataset_name, data_root, 0)
            requested_splits = config["experiment"]["splits"]
            split_ids = list(range(num_splits)) if requested_splits == "all" else requested_splits
            invalid = [split for split in split_ids if split >= num_splits]
            if invalid:
                raise ValueError(
                    f"Requested split(s) {invalid} exceed {dataset_name}'s {num_splits} official splits"
                )
            jobs = _job_descriptors(
                config,
                dataset_name,
                int(probe_data.num_node_features),
                int(probe_data.y.max().item()) + 1,
            )
        except Exception as exc:
            failure = {
                "run_id": str(uuid.uuid4()),
                "dataset": dataset_name,
                "status": "failed",
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
                "config": config,
                **environment,
            }
            _append_jsonl(output_dir / "runs.jsonl", failure)
            print(f"FAIL dataset {dataset_name}: {failure['error']}")
            exit_code = 1
            continue

        for split_id in split_ids:
            try:
                data, _, _ = load_dataset(dataset_name, data_root, split_id)
            except Exception as exc:
                failure = {
                    "run_id": str(uuid.uuid4()),
                    "dataset": dataset_name,
                    "split_id": split_id,
                    "status": "failed",
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc(),
                    "config": config,
                    **environment,
                }
                _append_jsonl(output_dir / "runs.jsonl", failure)
                print(f"FAIL dataset={dataset_name} split={split_id}: {failure['error']}")
                exit_code = 1
                continue

            for seed in config["experiment"]["seeds"]:
                for job in jobs:
                    _, failed = _run_job(
                        config,
                        data,
                        dataset_name,
                        split_id,
                        num_splits,
                        seed,
                        job,
                        device,
                        output_dir,
                        checkpoint_dir,
                        environment,
                    )
                    if failed:
                        exit_code = 1
    return exit_code

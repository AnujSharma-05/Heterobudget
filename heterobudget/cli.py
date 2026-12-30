import argparse
import json
import platform
import sys
import traceback
import uuid
from pathlib import Path
from typing import Any

import torch
import torch_geometric

from heterobudget.config import load_config, validate_config
from heterobudget.data.graph_stats import graph_statistics
from heterobudget.data.loader import HETEROPHILY_DATASETS, load_dataset
from heterobudget.evaluation.parameter_count import count_trainable_parameters
from heterobudget.experiments.run_baselines import build_model
from heterobudget.experiments.runner import DATASET_TASKS, run_experiment
from heterobudget.training.seed import seed_everything
from heterobudget.training.trainer import train_model
from heterobudget.utils.paths import PROJECT_ROOT, ensure_dir


MODEL_NAMES = (
    "mlp",
    "gcn",
    "residual_gcn",
    "graphsage",
    "untied_resgcn",
    "weight_tied_resgcn",
)


def get_device(requested: str) -> torch.device:
    if requested.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


def _config_path() -> Path:
    return PROJECT_ROOT / "configs" / "default.yaml"


def _resolve(path: str | Path) -> Path:
    result = Path(path)
    return result if result.is_absolute() else PROJECT_ROOT / result


def _append_jsonl(path: Path, record: dict[str, Any]) -> None:
    ensure_dir(path.parent)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, sort_keys=True, default=str) + "\n")


def _environment(device: torch.device) -> dict[str, str]:
    return {
        "device": str(device),
        "python_version": sys.version.split()[0],
        "torch_version": torch.__version__,
        "torch_geometric_version": torch_geometric.__version__,
        "platform": platform.platform(),
    }


def inspect_command(args: argparse.Namespace) -> int:
    defaults = load_config(None, _config_path())
    root = _resolve(args.root or defaults["data"]["root"])
    data, masks, num_splits = load_dataset(args.dataset, root, args.split)
    output = {
        "dataset": args.dataset,
        "split_id": args.split,
        "num_splits": num_splits,
        "mask_shapes": {name: list(mask.shape) for name, mask in masks.items()},
        "train_nodes": int(masks["train"].sum()),
        "val_nodes": int(masks["val"].sum()),
        "test_nodes": int(masks["test"].sum()),
        "graph": graph_statistics(data),
    }
    print(json.dumps(output, indent=2))
    return 0


def train_command(args: argparse.Namespace) -> int:
    config = load_config(args.config, _config_path())
    training = dict(config["training"])
    model_config = dict(config["model"])
    if args.hidden_channels is not None:
        model_config["hidden_channels"] = args.hidden_channels
    if args.num_layers is not None:
        model_config["num_layers"] = args.num_layers
    if args.epochs is not None:
        training["max_epochs"] = args.epochs
    model_config["dropout"] = training["dropout"]
    validate_config({
        **config,
        "training": training,
        "model": model_config,
    })

    run_id = str(uuid.uuid4())
    device = get_device(args.device)
    data = None
    model = None
    try:
        seed_everything(args.seed)
        data, _, num_splits = load_dataset(
            args.dataset,
            _resolve(args.root or config["data"]["root"]),
            args.split,
        )
        model = build_model(
            args.model,
            int(data.num_node_features),
            int(data.y.max().item()) + 1,
            model_config,
        )
        result = train_model(
            model,
            data,
            DATASET_TASKS[args.dataset],
            device,
            learning_rate=training["learning_rate"],
            weight_decay=training["weight_decay"],
            max_epochs=training["max_epochs"],
            patience=training["patience"],
        )
        status = "success"
        error = None
        error_traceback = None
    except Exception as exc:
        result = {}
        num_splits = None
        status = "failed"
        error = f"{type(exc).__name__}: {exc}"
        error_traceback = traceback.format_exc()

    output_dir = _resolve(config["experiment"]["output_dir"])
    record = {
        "run_id": run_id,
        "dataset": args.dataset,
        "model": args.model,
        "split_id": args.split,
        "seed": args.seed,
        "hidden_channels": model_config["hidden_channels"],
        "num_layers": model_config["num_layers"],
        "num_parameters": count_trainable_parameters(model) if model is not None else None,
        "num_splits": num_splits,
        "task": DATASET_TASKS.get(args.dataset),
        "config": config,
        "effective_training": training,
        "effective_model": model_config,
        "status": status,
        "error": error,
        "traceback": error_traceback,
        **_environment(device),
        **result,
    }
    snapshot_dir = ensure_dir(output_dir / "config_snapshots")
    (snapshot_dir / f"{run_id}.json").write_text(
        json.dumps({"config": config, "record": record}, indent=2, default=str),
        encoding="utf-8",
    )
    _append_jsonl(output_dir / "runs.jsonl", record)
    print(json.dumps(record, indent=2, default=str))
    return 0 if status == "success" else 1


def experiment_command(args: argparse.Namespace) -> int:
    config = load_config(args.config, _config_path())
    return run_experiment(config, root_override=args.root, device_name=args.device)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="heterobudget")
    subparsers = parser.add_subparsers(dest="command", required=True)

    inspect_parser = subparsers.add_parser("inspect")
    inspect_parser.add_argument("--dataset", required=True, choices=[*HETEROPHILY_DATASETS, "Cora"])
    inspect_parser.add_argument("--root")
    inspect_parser.add_argument("--split", type=int, default=0)
    inspect_parser.set_defaults(handler=inspect_command)

    train_parser = subparsers.add_parser("train")
    train_parser.add_argument("--dataset", required=True, choices=[*HETEROPHILY_DATASETS, "Cora"])
    train_parser.add_argument("--model", required=True, choices=MODEL_NAMES)
    train_parser.add_argument("--config")
    train_parser.add_argument("--split", type=int, default=0)
    train_parser.add_argument("--seed", type=int, default=1)
    train_parser.add_argument("--epochs", type=int)
    train_parser.add_argument("--hidden-channels", type=int)
    train_parser.add_argument("--num-layers", type=int)
    train_parser.add_argument("--root")
    train_parser.add_argument("--device", default="auto")
    train_parser.set_defaults(handler=train_command)

    experiment_parser = subparsers.add_parser("experiment")
    experiment_parser.add_argument("--config", required=True)
    experiment_parser.add_argument("--root")
    experiment_parser.add_argument("--device", default="auto")
    experiment_parser.set_defaults(handler=experiment_command)
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return args.handler(args)


if __name__ == "__main__":
    raise SystemExit(main())

import argparse
import json
import platform
import sys
import uuid
from pathlib import Path

import torch
import torch_geometric
import yaml

from heterobudget.config import deep_merge, load_yaml
from heterobudget.data.graph_stats import graph_statistics
from heterobudget.data.loader import HETEROPHILY_DATASETS, load_dataset
from heterobudget.evaluation.parameter_count import count_trainable_parameters
from heterobudget.experiments.run_baselines import build_model
from heterobudget.training.seed import seed_everything
from heterobudget.training.trainer import train_model
from heterobudget.utils.paths import PROJECT_ROOT, ensure_dir


def get_device(requested: str) -> torch.device:
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


def inspect_command(args: argparse.Namespace) -> int:
    data, masks, num_splits = load_dataset(args.dataset, args.root, args.split)
    stats = graph_statistics(data)
    output = {
        "dataset": args.dataset,
        "split_id": args.split,
        "num_splits": num_splits,
        "mask_shapes": {name: list(mask.shape) for name, mask in masks.items()},
        "train_nodes": int(masks["train"].sum()),
        "val_nodes": int(masks["val"].sum()),
        "test_nodes": int(masks["test"].sum()),
        "graph": stats,
    }
    print(json.dumps(output, indent=2))
    return 0


def train_command(args: argparse.Namespace) -> int:
    default_config = load_yaml(PROJECT_ROOT / "configs" / "default.yaml")
    training = default_config["training"]
    model_config = dict(default_config["model"])
    model_config["dropout"] = float(training["dropout"])
    model_config["hidden_channels"] = args.hidden_channels or model_config["hidden_channels"]
    model_config["num_layers"] = args.num_layers or model_config["num_layers"]
    training = dict(training)
    training["max_epochs"] = args.epochs or training["max_epochs"]

    data, masks, num_splits = load_dataset(args.dataset, args.root, args.split)
    task = "roc_auc" if args.dataset in {"Minesweeper", "Tolokers", "Questions"} else "accuracy"
    seed_everything(args.seed)
    device = get_device(args.device)

    model = build_model(
        args.model,
        int(data.num_node_features),
        int(data.y.max().item() + 1),
        model_config,
    )
    try:
        result = train_model(
            model,
            data,
            task,
            device,
            learning_rate=float(training["learning_rate"]),
            weight_decay=float(training["weight_decay"]),
            max_epochs=int(training["max_epochs"]),
            patience=int(training["patience"]),
        )
        status = "success"
        error = None
    except Exception as exc:
        result = {}
        status = "failed"
        error = f"{type(exc).__name__}: {exc}"

    record = {
        "run_id": str(uuid.uuid4()),
        "dataset": args.dataset,
        "model": args.model,
        "split_id": args.split,
        "seed": args.seed,
        "hidden_channels": model_config["hidden_channels"],
        "num_layers": model_config["num_layers"],
        "num_parameters": count_trainable_parameters(model),
        "num_splits": num_splits,
        "task": task,
        "device": str(device),
        "python_version": sys.version.split()[0],
        "torch_version": torch.__version__,
        "torch_geometric_version": torch_geometric.__version__,
        "platform": platform.platform(),
        "config": {"training": training, "model": model_config},
        "status": status,
        "error": error,
        **result,
    }
    raw_dir = ensure_dir(PROJECT_ROOT / "results" / "raw")
    with (raw_dir / "runs.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, default=str) + "\n")

    print(json.dumps(record, indent=2, default=str))
    return 0 if status == "success" else 1


def experiment_command(args: argparse.Namespace) -> int:
    config = load_yaml(args.config)
    datasets = config.get("datasets", ["Roman-Empire"])
    models = config.get("models", ["weight_tied_resgcn"])
    seeds = config.get("seeds", [1])
    splits = config.get("splits", [0])
    epochs = int(config.get("epochs", 5))

    exit_code = 0
    depths = config.get("depths", [int(config.get("num_layers", 2))])
    widths = config.get("hidden_width_grid", [int(config.get("hidden_channels", 64))])
    ablations = config.get("ablations")
    for dataset in datasets:
        for model_name in models:
            for split_id in splits:
                for seed in seeds:
                    for depth in depths:
                        for hidden_channels in widths:
                            namespace = argparse.Namespace(
                                dataset=dataset,
                                model=model_name,
                                split=split_id,
                                seed=seed,
                                hidden_channels=hidden_channels,
                                num_layers=depth,
                                epochs=epochs,
                                root=args.root,
                                device=args.device,
                            )
                            if train_command(namespace) != 0:
                                exit_code = 1
    return exit_code


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="heterobudget")
    subparsers = parser.add_subparsers(dest="command", required=True)

    inspect_parser = subparsers.add_parser("inspect")
    inspect_parser.add_argument("--dataset", required=True, choices=[*HETEROPHILY_DATASETS, "Cora"])
    inspect_parser.add_argument("--root", default=str(PROJECT_ROOT / "data"))
    inspect_parser.add_argument("--split", type=int, default=0)
    inspect_parser.set_defaults(handler=inspect_command)

    train_parser = subparsers.add_parser("train")
    train_parser.add_argument("--dataset", required=True)
    train_parser.add_argument("--model", required=True)
    train_parser.add_argument("--split", type=int, default=0)
    train_parser.add_argument("--seed", type=int, default=1)
    train_parser.add_argument("--epochs", type=int)
    train_parser.add_argument("--hidden-channels", type=int)
    train_parser.add_argument("--num-layers", type=int)
    train_parser.add_argument("--root", default=str(PROJECT_ROOT / "data"))
    train_parser.add_argument("--device", default="auto")
    train_parser.set_defaults(handler=train_command)

    experiment_parser = subparsers.add_parser("experiment")
    experiment_parser.add_argument("--config", required=True)
    experiment_parser.add_argument("--root", default=str(PROJECT_ROOT / "data"))
    experiment_parser.add_argument("--device", default="auto")
    experiment_parser.set_defaults(handler=experiment_command)
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return args.handler(args)


if __name__ == "__main__":
    raise SystemExit(main())

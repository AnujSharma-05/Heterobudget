import time
from typing import Any

import torch
from torch_geometric.data import Data

from heterobudget.evaluation.metrics import TaskType, compute_metrics
from heterobudget.evaluation.timing import measure_inference, synchronize
from heterobudget.training.early_stopping import EarlyStopping


def fit_model(
    model: torch.nn.Module,
    data: Data,
    task: TaskType,
    device: torch.device,
    learning_rate: float = 0.01,
    weight_decay: float = 0.0005,
    max_epochs: int = 500,
    patience: int = 100,
) -> dict[str, Any]:
    model = model.to(device)
    data = data.clone().to(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    stopper = EarlyStopping(patience=patience)
    history: list[dict[str, float | int]] = []
    started = time.perf_counter()

    for epoch in range(1, max_epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        logits = model(data.x, data.edge_index)
        loss = torch.nn.functional.cross_entropy(logits[data.train_mask], data.y[data.train_mask])
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            logits = model(data.x, data.edge_index)
            val_metrics = compute_metrics(logits, data.y, data.val_mask, task)
            val_primary = val_metrics["primary"]
            if val_primary is None:
                raise RuntimeError("Validation primary metric is unavailable")
        history.append({"epoch": epoch, "loss": float(loss.item()), "val_primary": float(val_primary)})
        if stopper.step(float(val_primary), model, epoch):
            break

    synchronize(device)
    train_seconds = time.perf_counter() - started
    stopper.restore(model)
    with torch.no_grad():
        best_logits = model(data.x, data.edge_index)
        best_val_metrics = compute_metrics(best_logits, data.y, data.val_mask, task)

    peak_memory_mb = None
    if device.type == "cuda":
        peak_memory_mb = float(torch.cuda.max_memory_allocated(device) / (1024 ** 2))

    return {
        "best_epoch": stopper.best_epoch,
        "best_val_metric": stopper.best_metric,
        "val_metrics": best_val_metrics,
        "train_seconds": train_seconds,
        "peak_memory_mb": peak_memory_mb,
        "epochs_run": len(history),
        "history": history,
    }


def evaluate_test(
    model: torch.nn.Module,
    data: Data,
    task: TaskType,
    device: torch.device,
) -> dict[str, float | None]:
    model = model.to(device)
    data = data.clone().to(device)
    model.eval()
    with torch.no_grad():
        logits = model(data.x, data.edge_index)
        test_metrics = compute_metrics(logits, data.y, data.test_mask, task)
    if test_metrics["primary"] is None:
        raise RuntimeError(
            f"Test primary metric is unavailable for task '{task}'; "
            "the selected test split may not contain all required classes"
        )

    inference_ms = measure_inference(model, lambda: model(data.x, data.edge_index), device)
    return {
        "test_metric": test_metrics["primary"],
        "accuracy": test_metrics["accuracy"],
        "roc_auc": test_metrics["roc_auc"],
        "macro_f1": test_metrics["macro_f1"],
        "inference_ms": inference_ms,
    }


def train_model(
    model: torch.nn.Module,
    data: Data,
    task: TaskType,
    device: torch.device,
    learning_rate: float = 0.01,
    weight_decay: float = 0.0005,
    max_epochs: int = 500,
    patience: int = 100,
) -> dict[str, Any]:
    fit = fit_model(
        model,
        data,
        task,
        device,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        max_epochs=max_epochs,
        patience=patience,
    )
    test = evaluate_test(model, data, task, device)
    return {
        "best_epoch": fit["best_epoch"],
        "best_val_metric": fit["best_val_metric"],
        "val_metric": fit["val_metrics"]["primary"],
        "test_metric": test["test_metric"],
        "accuracy": test["accuracy"],
        "roc_auc": test["roc_auc"],
        "macro_f1": test["macro_f1"],
        "train_seconds": fit["train_seconds"],
        "inference_ms": test["inference_ms"],
        "peak_memory_mb": fit["peak_memory_mb"],
        "epochs_run": fit["epochs_run"],
        "history": fit["history"],
    }

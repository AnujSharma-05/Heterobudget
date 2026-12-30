import time
from typing import Any

import torch
from torch import Tensor

from heterobudget.evaluation.metrics import TaskType, compute_metrics
from heterobudget.evaluation.timing import measure_inference, synchronize
from heterobudget.training.early_stopping import EarlyStopping


def train_model(
    model: torch.nn.Module,
    data: Any,
    task: TaskType,
    device: torch.device,
    learning_rate: float = 0.01,
    weight_decay: float = 0.0005,
    max_epochs: int = 500,
    patience: int = 100,
) -> dict[str, Any]:
    model = model.to(device)
    data = data.to(device)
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

    model.eval()
    with torch.no_grad():
        logits = model(data.x, data.edge_index)
        test_metrics = compute_metrics(logits, data.y, data.test_mask, task)
        val_metrics = compute_metrics(logits, data.y, data.val_mask, task)

    inference_ms = measure_inference(
        model,
        lambda: model(data.x, data.edge_index),
        device,
    )
    peak_memory_mb: float | None = None
    if device.type == "cuda":
        synchronize(device)
        peak_memory_mb = float(torch.cuda.max_memory_allocated(device) / (1024 ** 2))

    return {
        "best_epoch": stopper.best_epoch,
        "best_val_metric": stopper.best_metric,
        "val_metric": val_metrics["primary"],
        "test_metric": test_metrics["primary"],
        "accuracy": test_metrics["accuracy"],
        "roc_auc": test_metrics["roc_auc"],
        "macro_f1": test_metrics["macro_f1"],
        "train_seconds": train_seconds,
        "inference_ms": inference_ms,
        "peak_memory_mb": peak_memory_mb,
        "history": history,
    }

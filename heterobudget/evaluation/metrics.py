from typing import Literal

import torch
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score


TaskType = Literal["accuracy", "roc_auc"]


def compute_metrics(
    logits: torch.Tensor,
    labels: torch.Tensor,
    mask: torch.Tensor,
    task: TaskType,
) -> dict[str, float | None]:
    mask = mask.bool()
    y_true = labels[mask].detach().cpu().numpy()
    y_pred = logits[mask].argmax(dim=-1).detach().cpu().numpy()

    accuracy = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro"))

    roc_auc: float | None = None
    if task == "roc_auc":
        if len(set(y_true.tolist())) == 2:
            probabilities = torch.softmax(logits[mask].detach().float().cpu(), dim=-1)
            roc_auc = float(roc_auc_score(y_true, probabilities[:, 1].numpy()))
        else:
            roc_auc = None

    primary = accuracy if task == "accuracy" else roc_auc
    return {
        "primary": primary,
        "accuracy": accuracy,
        "roc_auc": roc_auc,
        "macro_f1": macro_f1,
    }

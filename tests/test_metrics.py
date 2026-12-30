import pytest
import torch

from heterobudget.evaluation.metrics import compute_metrics


def test_accuracy_known_example():
    logits = torch.tensor([[3.0, 1.0], [1.0, 2.0], [0.0, 5.0]])
    labels = torch.tensor([0, 1, 1])
    mask = torch.tensor([True, True, True])
    metrics = compute_metrics(logits, labels, mask, "accuracy")
    assert metrics["accuracy"] == 1.0
    assert metrics["macro_f1"] == 1.0


def test_binary_roc_auc_known_example():
    logits = torch.tensor([[2.0, -1.0], [-1.0, 2.0], [1.0, -2.0], [-2.0, 1.0]])
    labels = torch.tensor([0, 1, 0, 1])
    metrics = compute_metrics(logits, labels, torch.ones(4, dtype=torch.bool), "roc_auc")
    assert metrics["roc_auc"] == 1.0

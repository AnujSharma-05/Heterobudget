import pytest
import torch
from torch_geometric.data import Data

from heterobudget.evaluation.metrics import compute_metrics
from heterobudget.training.trainer import evaluate_test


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


def test_test_evaluation_rejects_single_class_roc_auc_split():
    data = Data(
        x=torch.ones((2, 1)),
        edge_index=torch.tensor([[0, 1], [1, 0]]),
        y=torch.tensor([0, 0]),
        test_mask=torch.tensor([True, True]),
    )
    class NodeClassifier(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(1, 2)

        def forward(self, x, edge_index):
            return self.linear(x)

    model = NodeClassifier()

    with pytest.raises(RuntimeError, match="Test primary metric is unavailable"):
        evaluate_test(model, data, "roc_auc", torch.device("cpu"))

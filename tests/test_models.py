import torch

from heterobudget.models import (
    GCN,
    GraphSAGE,
    MLP,
    ResidualGCN,
    UntiedResidualGCN,
    WeightTiedResidualGCN,
)


def small_graph():
    x = torch.randn(6, 5)
    edge_index = torch.tensor([[0, 1, 2, 3, 4, 5, 0], [1, 2, 3, 4, 5, 0, 2]])
    return x, edge_index


def test_all_models_forward_backward():
    x, edge_index = small_graph()
    models = [
        MLP(5, 8, 3),
        GCN(5, 8, 3, num_layers=2),
        GraphSAGE(5, 8, 3, num_layers=2),
        ResidualGCN(5, 8, 3, num_layers=2),
        UntiedResidualGCN(5, 8, 3, num_layers=2),
        WeightTiedResidualGCN(5, 8, 3, num_layers=2),
    ]
    for model in models:
        logits = model(x, edge_index) if not isinstance(model, MLP) else model(x)
        assert logits.shape == (6, 3)
        logits.sum().backward()


def test_mlp_ignores_edge_index():
    x, edge_index = small_graph()
    model = MLP(5, 8, 3, dropout=0.0)
    first = model(x, edge_index)
    second = model(x, torch.flip(edge_index, dims=[1]))
    assert torch.equal(first, second)


def test_mlp_depth_matches_configured_linear_layers():
    model = MLP(5, 8, 3, dropout=0.0, num_layers=4)
    x, edge_index = small_graph()

    assert model.num_layers == 4
    assert sum(isinstance(module, torch.nn.Linear) for module in model.modules()) == 4
    assert model(x, edge_index).shape == (x.shape[0], 3)

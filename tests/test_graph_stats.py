import torch
from torch_geometric.data import Data

from heterobudget.data.graph_stats import graph_statistics


def test_graph_statistics():
    data = Data(
        x=torch.ones(4, 3),
        edge_index=torch.tensor([[0, 1, 1, 2, 3], [1, 0, 2, 1, 2]]),
        y=torch.tensor([0, 0, 1, 1]),
    )
    data.train_mask = torch.tensor([True, True, True, False])
    data.val_mask = torch.tensor([False, False, False, True])
    data.test_mask = torch.tensor([False, False, False, False])
    stats = graph_statistics(data)
    assert stats["num_nodes"] == 4
    assert stats["num_directed_edge_entries"] == 5
    assert stats["num_unique_undirected_edges"] == 3
    assert stats["edge_homophily"] == 0.6

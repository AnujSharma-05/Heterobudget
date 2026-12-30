from collections import Counter

import torch
from torch_geometric.data import Data


def graph_statistics(data: Data) -> dict:
    num_nodes = int(data.num_nodes)
    edge_index = data.edge_index
    num_entries = int(edge_index.size(1))

    undirected_pairs = torch.stack((
        torch.minimum(edge_index[0], edge_index[1]),
        torch.maximum(edge_index[0], edge_index[1]),
    ), dim=0)
    unique_edges = torch.unique(undirected_pairs, dim=1).size(1)
    row = edge_index[0]
    degree = torch.bincount(row, minlength=num_nodes)

    labels = data.y
    same = labels[edge_index[0]] == labels[edge_index[1]]
    edge_homophily = float(same.sum().item() / num_entries) if num_entries else 0.0
    label_counts = Counter(int(label) for label in labels.tolist())

    local_homophily: dict[int, float] = {}
    labelled_mask = torch.ones(num_nodes, dtype=torch.bool)
    if hasattr(data, "train_mask") or hasattr(data, "val_mask") or hasattr(data, "test_mask"):
        labelled_mask = torch.zeros(num_nodes, dtype=torch.bool)
        for name in ("train_mask", "val_mask", "test_mask"):
            if hasattr(data, name):
                labelled_mask |= getattr(data, name)
    for node in labelled_mask.nonzero(as_tuple=False).view(-1).tolist():
        neighbours = edge_index[1, edge_index[0] == node]
        labelled_neighbours = neighbours[labelled_mask[neighbours]]
        if labelled_neighbours.numel():
            local_homophily[node] = float(
                (labels[labelled_neighbours] == labels[node]).float().mean().item()
            )

    return {
        "num_nodes": num_nodes,
        "num_directed_edge_entries": num_entries,
        "num_unique_undirected_edges": unique_edges,
        "num_features": int(data.num_node_features),
        "num_classes": int(data.y.max().item() + 1),
        "average_degree": float(degree.float().mean().item()),
        "minimum_degree": int(degree.min().item()) if num_nodes else 0,
        "maximum_degree": int(degree.max().item()) if num_nodes else 0,
        "isolated_nodes": int((degree == 0).sum().item()),
        "edge_homophily": edge_homophily,
        "class_distribution": dict(sorted(label_counts.items())),
        "local_homophily": local_homophily,
    }

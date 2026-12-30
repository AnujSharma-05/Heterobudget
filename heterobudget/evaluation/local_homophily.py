from typing import Iterable

import torch


def test_nodes_by_local_homophily(
    data,
    predictions: torch.Tensor,
    test_mask: torch.Tensor,
    bins: Iterable[float] = (0.0, 0.25, 0.5, 0.75, 1.0001),
) -> dict[str, dict[str, float | int]]:
    local: list[float] = []
    for node in test_mask.nonzero(as_tuple=False).view(-1).tolist():
        neighbours = data.edge_index[1, data.edge_index[0] == node]
        if neighbours.numel() == 0:
            continue
        value = float((data.y[neighbours] == data.y[node]).float().mean().item())
        local.append(value)

    test_nodes = test_mask.nonzero(as_tuple=False).view(-1)
    nodes_with_local = []
    values = []
    for node in test_nodes.tolist():
        neighbours = data.edge_index[1, data.edge_index[0] == node]
        if neighbours.numel():
            nodes_with_local.append(node)
            values.append(float((data.y[neighbours] == data.y[node]).float().mean().item()))

    edges = list(bins)
    results: dict[str, dict[str, float | int]] = {}
    for low, high in zip(edges[:-1], edges[1:]):
        indices = [
            node for node, value in zip(nodes_with_local, values)
            if low <= value < high
        ]
        if indices:
            node_tensor = torch.tensor(indices, device=predictions.device)
            correct = (predictions[node_tensor] == data.y[node_tensor].to(predictions.device)).float().mean().item()
        else:
            correct = 0.0
        results[f"[{low:.2f},{high:.2f})"] = {"count": len(indices), "accuracy": correct}
    return results

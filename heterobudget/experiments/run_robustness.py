import torch


def remove_edges(
    edge_index: torch.Tensor,
    fraction: float,
    seed: int,
) -> torch.Tensor:
    if not 0.0 <= fraction <= 1.0:
        raise ValueError("fraction must be between 0 and 1")
    generator = torch.Generator()
    generator.manual_seed(seed)
    keep = torch.rand(edge_index.size(1), generator=generator) >= fraction
    return edge_index[:, keep]

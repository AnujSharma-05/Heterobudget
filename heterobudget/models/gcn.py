import torch
from torch import Tensor, nn
from torch_geometric.nn import GCNConv


class GCN(nn.Module):
    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        num_classes: int,
        num_layers: int = 2,
        dropout: float = 0.5,
        add_self_loops: bool = True,
        normalize: bool = True,
        cached: bool = False,
    ) -> None:
        super().__init__()
        if num_layers < 1:
            raise ValueError("num_layers must be at least 1")
        self.dropout = nn.Dropout(dropout)
        layers: list[GCNConv] = []
        if num_layers == 1:
            layers.append(GCNConv(in_channels, num_classes, add_self_loops=add_self_loops,
                                  normalize=normalize, cached=cached))
        else:
            layers.append(GCNConv(in_channels, hidden_channels, add_self_loops=add_self_loops,
                                  normalize=normalize, cached=cached))
            for _ in range(num_layers - 2):
                layers.append(GCNConv(hidden_channels, hidden_channels, add_self_loops=add_self_loops,
                                      normalize=normalize, cached=cached))
            layers.append(GCNConv(hidden_channels, num_classes, add_self_loops=add_self_loops,
                                  normalize=normalize, cached=cached))
        self.convs = nn.ModuleList(layers)
        self.num_layers = num_layers

    def forward(self, x: Tensor, edge_index: Tensor) -> Tensor:
        for index, conv in enumerate(self.convs):
            x = conv(x, edge_index)
            if index != self.num_layers - 1:
                x = torch.relu(x)
                x = self.dropout(x)
        return x

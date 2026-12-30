import torch
from torch import Tensor, nn
from torch_geometric.nn import GCNConv


class WeightTiedResidualGCN(nn.Module):
    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        num_classes: int,
        num_layers: int = 2,
        dropout: float = 0.5,
        residual: bool = True,
        layer_norm: bool = True,
        add_self_loops: bool = True,
        normalize: bool = True,
        cached: bool = False,
    ) -> None:
        super().__init__()
        self.input = nn.Linear(in_channels, hidden_channels)
        self.prop = GCNConv(hidden_channels, hidden_channels, bias=True,
                            add_self_loops=add_self_loops, normalize=normalize, cached=cached)
        self.norm = nn.LayerNorm(hidden_channels, elementwise_affine=False) if layer_norm else nn.Identity()
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_channels, num_classes)
        self.residual = residual
        self.num_layers = num_layers

    def forward(self, x: Tensor, edge_index: Tensor) -> Tensor:
        h = torch.relu(self.input(x))
        h = self.dropout(h)
        for _ in range(self.num_layers):
            propagated = torch.relu(self.prop(h, edge_index))
            propagated = self.dropout(propagated)
            h = h + propagated if self.residual else propagated
            h = self.norm(h)
        return self.classifier(h)


class UntiedResidualGCN(nn.Module):
    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        num_classes: int,
        num_layers: int = 2,
        dropout: float = 0.5,
        residual: bool = True,
        layer_norm: bool = True,
        add_self_loops: bool = True,
        normalize: bool = True,
        cached: bool = False,
    ) -> None:
        super().__init__()
        self.input = nn.Linear(in_channels, hidden_channels)
        self.props = nn.ModuleList([
            GCNConv(hidden_channels, hidden_channels, bias=True,
                    add_self_loops=add_self_loops, normalize=normalize, cached=cached)
            for _ in range(num_layers)
        ])
        self.norm = nn.LayerNorm(hidden_channels, elementwise_affine=False) if layer_norm else nn.Identity()
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_channels, num_classes)
        self.residual = residual
        self.num_layers = num_layers

    def forward(self, x: Tensor, edge_index: Tensor) -> Tensor:
        h = torch.relu(self.input(x))
        h = self.dropout(h)
        for prop in self.props:
            propagated = torch.relu(prop(h, edge_index))
            propagated = self.dropout(propagated)
            h = h + propagated if self.residual else propagated
            h = self.norm(h)
        return self.classifier(h)

import torch
from torch import Tensor, nn


class MLP(nn.Module):
    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        num_classes: int,
        dropout: float = 0.5,
        num_layers: int = 2,
    ) -> None:
        super().__init__()
        if num_layers < 1:
            raise ValueError("num_layers must be at least 1")
        self.input = nn.Linear(
            in_channels,
            num_classes if num_layers == 1 else hidden_channels,
        )
        self.hidden_layers = nn.ModuleList(
            nn.Linear(hidden_channels, hidden_channels)
            for _ in range(max(0, num_layers - 2))
        )
        self.classifier = (
            nn.Identity()
            if num_layers == 1
            else nn.Linear(hidden_channels, num_classes)
        )
        self.dropout = nn.Dropout(dropout)
        self.num_layers = num_layers

    def forward(self, x: Tensor, edge_index: Tensor | None = None) -> Tensor:
        h = self.input(x)
        if self.num_layers == 1:
            return h
        h = self.dropout(torch.relu(h))
        for layer in self.hidden_layers:
            h = self.dropout(torch.relu(layer(h)))
        return self.classifier(h)

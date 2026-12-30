import torch
from torch import Tensor, nn


class MLP(nn.Module):
    def __init__(self, in_channels: int, hidden_channels: int, num_classes: int, dropout: float = 0.5) -> None:
        super().__init__()
        self.input = nn.Linear(in_channels, hidden_channels)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_channels, num_classes)

    def forward(self, x: Tensor, edge_index: Tensor | None = None) -> Tensor:
        h = torch.relu(self.input(x))
        h = self.dropout(h)
        return self.classifier(h)

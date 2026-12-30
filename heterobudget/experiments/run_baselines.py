from typing import Any

import torch

from heterobudget.models import (
    GCN,
    GraphSAGE,
    MLP,
    ResidualGCN,
    UntiedResidualGCN,
    WeightTiedResidualGCN,
)


def build_model(name: str, in_channels: int, num_classes: int, model_config: dict[str, Any]) -> torch.nn.Module:
    hidden = int(model_config["hidden_channels"])
    layers = int(model_config["num_layers"])
    dropout = float(model_config["dropout"])
    residual = bool(model_config.get("residual", True))
    layer_norm = bool(model_config.get("layer_norm", True))
    add_self_loops = bool(model_config.get("add_self_loops", True))
    normalize = bool(model_config.get("normalize", True))
    cached = bool(model_config.get("cached", False))

    if name == "mlp":
        return MLP(in_channels, hidden, num_classes, dropout)
    if name == "gcn":
        return GCN(in_channels, hidden, num_classes, layers, dropout, add_self_loops, normalize, cached)
    if name == "graphsage":
        return GraphSAGE(in_channels, hidden, num_classes, layers, dropout)
    if name == "residual_gcn":
        return ResidualGCN(in_channels, hidden, num_classes, layers, dropout, residual, layer_norm,
                           add_self_loops, normalize, cached)
    if name == "untied_resgcn":
        return UntiedResidualGCN(in_channels, hidden, num_classes, layers, dropout, residual, layer_norm,
                                 add_self_loops, normalize, cached)
    if name == "weight_tied_resgcn":
        return WeightTiedResidualGCN(in_channels, hidden, num_classes, layers, dropout, residual, layer_norm,
                                     add_self_loops, normalize, cached)
    raise ValueError(f"Unknown model '{name}'")

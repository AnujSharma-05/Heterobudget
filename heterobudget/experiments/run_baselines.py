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

MODEL_ALIASES = {"residual_gcn": "weight_tied_resgcn"}


def canonical_model_name(name: str) -> str:
    return MODEL_ALIASES.get(name, name)


def unique_model_names(names: list[str]) -> list[str]:
    unique: list[str] = []
    seen: set[str] = set()
    for name in names:
        canonical = canonical_model_name(name)
        if canonical not in seen:
            seen.add(canonical)
            unique.append(canonical)
    return unique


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
        return MLP(in_channels, hidden, num_classes, dropout, layers)
    if name == "gcn":
        return GCN(in_channels, hidden, num_classes, layers, dropout, add_self_loops, normalize, cached)
    if name == "graphsage":
        return GraphSAGE(in_channels, hidden, num_classes, layers, dropout)
    name = canonical_model_name(name)
    if name == "untied_resgcn":
        return UntiedResidualGCN(in_channels, hidden, num_classes, layers, dropout, residual, layer_norm,
                                 add_self_loops, normalize, cached)
    if name == "weight_tied_resgcn":
        return WeightTiedResidualGCN(in_channels, hidden, num_classes, layers, dropout, residual, layer_norm,
                                     add_self_loops, normalize, cached)
    raise ValueError(f"Unknown model '{name}'")

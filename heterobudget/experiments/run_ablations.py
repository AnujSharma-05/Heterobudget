
def ablation_configurations() -> list[dict]:
    configurations = []
    for residual in (True, False):
        configurations.append({"residual": residual, "layer_norm": True})
    for layer_norm in (True, False):
        configurations.append({"residual": True, "layer_norm": layer_norm})
    for depth in (2, 4, 8):
        configurations.append({"residual": True, "layer_norm": True, "num_layers": depth})
    return configurations

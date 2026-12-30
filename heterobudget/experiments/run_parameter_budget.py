from collections.abc import Iterable


def parameter_width_grid(config: dict) -> Iterable[int]:
    return config.get("hidden_width_grid", [16, 24, 32, 48, 64, 96, 128])

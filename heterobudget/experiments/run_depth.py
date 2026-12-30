from collections.abc import Iterable


def depth_grid(config: dict) -> Iterable[int]:
    return config.get("depths", [2, 4, 8])

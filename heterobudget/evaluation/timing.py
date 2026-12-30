import time
from collections.abc import Callable
from typing import Any

import torch


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def measure_inference(
    model: torch.nn.Module,
    forward: Callable[[], Any],
    device: torch.device,
    warmup: int = 10,
    repetitions: int = 30,
) -> float:
    model.eval()
    with torch.no_grad():
        for _ in range(warmup):
            forward()
        synchronize(device)
        start = time.perf_counter()
        for _ in range(repetitions):
            forward()
        synchronize(device)
    elapsed = time.perf_counter() - start
    return elapsed * 1000.0 / repetitions

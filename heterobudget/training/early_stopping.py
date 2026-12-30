import copy

import torch


class EarlyStopping:
    def __init__(self, patience: int) -> None:
        self.patience = patience
        self.best_metric = float("-inf")
        self.best_state: dict[str, torch.Tensor] | None = None
        self.best_epoch = 0
        self.bad_epochs = 0

    def step(self, metric: float, model: torch.nn.Module, epoch: int) -> bool:
        if metric > self.best_metric:
            self.best_metric = metric
            self.best_epoch = epoch
            self.best_state = copy.deepcopy(model.state_dict())
            self.bad_epochs = 0
            return False
        self.bad_epochs += 1
        return self.bad_epochs >= self.patience

    def restore(self, model: torch.nn.Module) -> None:
        if self.best_state is not None:
            model.load_state_dict(self.best_state)

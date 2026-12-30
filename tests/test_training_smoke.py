import torch

from heterobudget.models import WeightTiedResidualGCN
from heterobudget.training.early_stopping import EarlyStopping


def test_early_stopping_restores_best_state():
    model = torch.nn.Linear(3, 2)
    initial = {name: value.clone() for name, value in model.state_dict().items()}
    stopper = EarlyStopping(patience=2)
    stopper.step(0.8, model, 1)
    with torch.no_grad():
        model.weight.zero_()
    stopper.restore(model)
    assert torch.equal(model.state_dict()["weight"], initial["weight"])

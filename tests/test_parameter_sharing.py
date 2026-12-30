import torch

from heterobudget.evaluation.parameter_count import count_trainable_parameters
from heterobudget.models import UntiedResidualGCN, WeightTiedResidualGCN


def test_weight_tied_module_identity():
    tied = WeightTiedResidualGCN(7, 16, 4, num_layers=4)
    untied = UntiedResidualGCN(7, 16, 4, num_layers=4)
    assert tied.prop is tied.prop
    assert len(untied.props) == 4
    assert len({id(module) for module in untied.props}) == 4
    assert count_trainable_parameters(tied) < count_trainable_parameters(untied)

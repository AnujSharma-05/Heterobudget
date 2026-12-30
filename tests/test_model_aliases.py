from heterobudget.experiments.run_baselines import unique_model_names
from heterobudget.models import ResidualGCN, UntiedResidualGCN, WeightTiedResidualGCN


def test_residual_gcn_aliases_tied_model_not_untied():
    assert ResidualGCN is WeightTiedResidualGCN
    assert ResidualGCN is not UntiedResidualGCN
    assert unique_model_names(["residual_gcn", "weight_tied_resgcn"]) == ["weight_tied_resgcn"]
    assert unique_model_names(["residual_gcn", "untied_resgcn"]) == [
        "weight_tied_resgcn",
        "untied_resgcn",
    ]

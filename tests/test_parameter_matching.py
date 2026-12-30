from heterobudget.evaluation.parameter_matching import find_parameter_matched_pair
from heterobudget.models import UntiedResidualGCN, WeightTiedResidualGCN


def test_parameter_search_uses_integer_widths_and_reports_actual_counts():
    pair = find_parameter_matched_pair(
        lambda width, depth: WeightTiedResidualGCN(5, width, 3, num_layers=depth),
        lambda width, depth: UntiedResidualGCN(5, width, 3, num_layers=depth),
        widths=range(8, 25),
        tied_layers=2,
        untied_layers=2,
        tolerance=0.05,
    )
    assert pair is not None
    widths, counts = pair
    assert isinstance(widths["tied_width"], int)
    assert isinstance(widths["untied_width"], int)
    assert counts["tied_parameters"] > 0
    assert counts["untied_parameters"] > 0
    assert counts["relative_difference"] >= 0
    assert counts["within_tolerance"] == (counts["relative_difference"] <= 0.05)


def test_parameter_search_reports_nearest_pair_outside_tolerance():
    pair = find_parameter_matched_pair(
        lambda width, depth: WeightTiedResidualGCN(5, width, 3, num_layers=depth),
        lambda width, depth: UntiedResidualGCN(5, width, 3, num_layers=depth),
        widths=[8],
        tied_layers=1,
        untied_layers=4,
        tolerance=0.01,
    )
    assert pair is not None
    assert pair[1]["within_tolerance"] is False

from collections.abc import Iterable

from heterobudget.evaluation.parameter_count import count_trainable_parameters


def find_parameter_matched_pair(
    tied_factory,
    untied_factory,
    widths: Iterable[int],
    tied_layers: int,
    untied_layers: int,
    tolerance: float = 0.05,
) -> tuple[dict[str, int], dict[str, int | float]] | None:
    if not 0.0 <= tolerance < 1.0:
        raise ValueError("tolerance must be in [0, 1)")
    candidate_widths = sorted(set(widths))
    if not candidate_widths:
        return None
    if any(not isinstance(width, int) or isinstance(width, bool) or width < 1 for width in candidate_widths):
        raise ValueError("candidate widths must be positive integers")

    tied_matches: list[tuple[int, int]] = []
    untied_matches: list[tuple[int, int]] = []

    for width in candidate_widths:
        tied = tied_factory(width, tied_layers)
        untied = untied_factory(width, untied_layers)
        tied_matches.append((width, count_trainable_parameters(tied)))
        untied_matches.append((width, count_trainable_parameters(untied)))

    best = None
    best_difference = float("inf")
    for tied_width, tied_count in tied_matches:
        for untied_width, untied_count in untied_matches:
            difference = abs(tied_count - untied_count) / max(tied_count, untied_count)
            if difference < best_difference:
                best_difference = difference
                best = (tied_width, untied_width, tied_count, untied_count)

    if best is None:
        return None
    tied_width, untied_width, tied_count, untied_count = best
    return (
        {"tied_width": tied_width, "untied_width": untied_width},
        {
            "tied_parameters": tied_count,
            "untied_parameters": untied_count,
            "relative_difference": best_difference,
            "within_tolerance": best_difference <= tolerance,
        },
    )

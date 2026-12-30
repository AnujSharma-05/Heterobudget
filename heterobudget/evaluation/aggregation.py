from collections import defaultdict
from statistics import mean, stdev


def aggregate(records: list[dict], metric: str) -> dict[str, float | int | None]:
    values = [
        float(record[metric])
        for record in records
        if record.get(metric) is not None and record.get("status") == "success"
    ]
    if not values:
        return {"mean": None, "std": None, "count": 0}
    return {
        "mean": mean(values),
        "std": stdev(values) if len(values) > 1 else 0.0,
        "count": len(values),
    }


def aggregate_by(
    records: list[dict],
    key: str,
    metric: str,
) -> dict[str, dict[str, float | int | None]]:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for record in records:
        grouped[str(record[key])].append(record)
    return {group: aggregate(items, metric) for group, items in sorted(grouped.items())}

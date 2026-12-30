import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from heterobudget.utils.paths import PROJECT_ROOT, ensure_dir


GROUP_FIELDS = (
    "dataset",
    "model",
    "variant",
    "task",
    "num_layers",
    "hidden_channels",
    "num_parameters",
)
CSV_FIELDS = (*GROUP_FIELDS, "run_count", "mean_test_metric", "std_test_metric")


def read_run_records(path: str | Path) -> list[dict[str, Any]]:
    source = Path(path)
    records = []
    with source.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {source}:{line_number}: {exc}") from exc
            if not isinstance(record, dict):
                raise TypeError(f"Expected a JSON object at {source}:{line_number}")
            records.append(record)
    return records


def summarize_runs(records: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    successful = [record for record in records if record.get("status") == "success"]
    failed = [record for record in records if record.get("status") == "failed"]
    if not successful:
        raise ValueError("No successful run records are available for aggregation")

    seen_keys: set[str] = set()
    grouped: dict[tuple[Any, ...], list[float]] = defaultdict(list)
    for record in successful:
        required = (*GROUP_FIELDS, "test_metric", "run_key")
        missing = [key for key in required if key not in record]
        if missing:
            raise ValueError(f"Successful run record is missing required fields: {', '.join(missing)}")
        run_key = record["run_key"]
        if not isinstance(run_key, str) or not run_key:
            raise ValueError("Successful run record has an invalid run_key")
        if run_key in seen_keys:
            raise ValueError(f"Duplicate successful run_key in raw records: {run_key}")
        seen_keys.add(run_key)

        metric = record["test_metric"]
        if not isinstance(metric, (int, float)) or isinstance(metric, bool) or not math.isfinite(metric):
            raise ValueError(f"Successful run {run_key} has an invalid test_metric: {metric!r}")
        key = tuple(record[field] for field in GROUP_FIELDS)
        grouped[key].append(float(metric))

    summaries = []
    for key, values in sorted(grouped.items(), key=lambda item: tuple(str(part) for part in item[0])):
        summary = dict(zip(GROUP_FIELDS, key))
        summary.update({
            "run_count": len(values),
            "mean_test_metric": mean(values),
            "std_test_metric": stdev(values) if len(values) > 1 else 0.0,
        })
        summaries.append(summary)
    return summaries, failed


def _is_one_split_one_seed(records: list[dict[str, Any]]) -> bool:
    successful = [record for record in records if record.get("status") == "success"]
    return (
        bool(successful)
        and all("split_id" in record and "seed" in record for record in successful)
        and len({record["split_id"] for record in successful}) == 1
        and len({record["seed"] for record in successful}) == 1
    )


def _write_summary_csv(path: Path, summaries: list[dict[str, Any]]) -> None:
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(summaries)


def _write_summary_markdown(
    path: Path,
    summaries: list[dict[str, Any]],
    successful_count: int,
    failed_count: int,
    expected_runs: int | None,
    one_split_one_seed: bool,
) -> bool:
    partial = expected_runs is not None and successful_count < expected_runs
    if one_split_one_seed:
        title = "Preliminary: one split, one seed"
    else:
        title = "Partial experimental results" if partial else "Experimental results"
    lines = [
        f"# {title}",
        "",
        f"Successful runs: {successful_count}; failed runs: {failed_count}.",
    ]
    if expected_runs is not None:
        lines.append(f"Planned run records: {expected_runs}.")
    lines.extend([
        "",
        "| Dataset | Model | Variant | Task metric | Layers | Width | Parameters | Runs | Mean test metric ± std. dev. |",
        "|---|---|---|---|---:|---:|---:|---:|---:|",
    ])
    for row in summaries:
        variant = row["variant"] if row["variant"] is not None else "-"
        lines.append(
            f"| {row['dataset']} | {row['model']} | {variant} | {row['task']} | "
            f"{row['num_layers']} | {row['hidden_channels']} | {row['num_parameters']} | "
            f"{row['run_count']} | {row['mean_test_metric']:.4f} ± {row['std_test_metric']:.4f} |"
        )
    lines.extend([
        "",
        "The table is aggregated from successful raw run records. Standard deviation is the sample standard deviation; it is 0 for a single run. Test metrics were not used for model or hyperparameter selection.",
        "",
    ])
    ensure_dir(path.parent)
    path.write_text("\n".join(lines), encoding="utf-8")
    return partial


def _write_parameter_plot(path: Path, records: list[dict[str, Any]], partial: bool) -> None:
    datasets = sorted({record["dataset"] for record in records if record.get("status") == "success"})
    models = sorted({record["model"] for record in records if record.get("status") == "success"})
    colors = {
        dataset: plt.get_cmap("tab10")(index % 10)
        for index, dataset in enumerate(datasets)
    }
    markers = ("o", "s", "^", "D", "v", "P", "X")
    marker_by_model = {model: markers[index % len(markers)] for index, model in enumerate(models)}

    figure, axis = plt.subplots(figsize=(12, 6))
    for dataset in datasets:
        for model in models:
            rows = [
                record for record in records
                if record.get("status") == "success"
                and record["dataset"] == dataset
                and record["model"] == model
            ]
            if rows:
                axis.scatter(
                    [record["num_parameters"] for record in rows],
                    [record["test_metric"] for record in rows],
                    color=[colors[dataset]],
                    marker=marker_by_model[model],
                    alpha=0.75,
                    label=f"{dataset} / {model}",
                )
    axis.set_xlabel("Trainable parameters")
    axis.set_ylabel("Test primary metric (accuracy or ROC-AUC)")
    if _is_one_split_one_seed(records):
        title = "Preliminary: one split, one seed — test metric vs. parameter count"
    else:
        title = "Partial results: test metric vs. parameter count" if partial else "Test metric vs. parameter count"
    axis.set_title(title)
    axis.grid(True, alpha=0.25)
    axis.legend(
        fontsize="small",
        loc="center left",
        bbox_to_anchor=(1.02, 0.5),
        borderaxespad=0.0,
    )
    figure.tight_layout(rect=(0, 0, 0.76, 1))
    ensure_dir(path.parent)
    figure.savefig(path, dpi=180)
    plt.close(figure)


def main() -> int:
    parser = argparse.ArgumentParser(description="Aggregate and plot raw HeteroBudget run records.")
    parser.add_argument("--input", default="results/raw/phase3/runs.jsonl")
    parser.add_argument("--output-dir", default="results/aggregated")
    parser.add_argument("--plot", default="results/figures/test_metric_vs_parameters.png")
    parser.add_argument("--expected-runs", type=int, default=970)
    args = parser.parse_args()

    source = Path(args.input)
    if not source.is_absolute():
        source = PROJECT_ROOT / source
    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = PROJECT_ROOT / output_dir
    plot_path = Path(args.plot)
    if not plot_path.is_absolute():
        plot_path = PROJECT_ROOT / plot_path
    if args.expected_runs < 1:
        parser.error("--expected-runs must be positive")

    records = read_run_records(source)
    summaries, failures = summarize_runs(records)
    successful_count = sum(row["run_count"] for row in summaries)
    partial = _write_summary_markdown(
        output_dir / "summary.md",
        summaries,
        successful_count,
        len(failures),
        args.expected_runs,
        _is_one_split_one_seed(records),
    )
    _write_summary_csv(output_dir / "summary.csv", summaries)
    _write_parameter_plot(plot_path, records, partial)
    print(
        f"{'Partial' if partial else 'Complete'} summary: "
        f"{successful_count} successful, {len(failures)} failed; "
        f"wrote {output_dir / 'summary.csv'} and {plot_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

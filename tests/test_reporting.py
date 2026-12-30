import csv
import json
import sys

from heterobudget.evaluation.reporting import main


def test_reporting_uses_successful_raw_runs_and_marks_partial(monkeypatch, tmp_path):
    source = tmp_path / "runs.jsonl"
    successful = {
        "run_key": "valid-run",
        "dataset": "Roman-Empire",
        "model": "weight_tied_resgcn",
        "variant": None,
        "task": "accuracy",
        "num_layers": 4,
        "hidden_channels": 64,
        "num_parameters": 120,
        "split_id": 0,
        "seed": 1,
        "test_metric": 0.75,
        "status": "success",
    }
    failed = {"run_key": "failed-run", "status": "failed"}
    source.write_text(
        "\n".join(json.dumps(row) for row in (successful, failed)) + "\n",
        encoding="utf-8",
    )
    output_dir = tmp_path / "aggregated"
    plot_path = tmp_path / "test_metric.png"
    monkeypatch.setattr(sys, "argv", [
        "reporting",
        "--input", str(source),
        "--output-dir", str(output_dir),
        "--plot", str(plot_path),
        "--expected-runs", "2",
    ])

    assert main() == 0
    with (output_dir / "summary.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 1
    assert rows[0]["run_count"] == "1"
    assert rows[0]["mean_test_metric"] == "0.75"
    summary = (output_dir / "summary.md").read_text(encoding="utf-8")
    assert "# Preliminary: one split, one seed" in summary
    assert "failed runs: 1" in summary
    assert plot_path.exists() and plot_path.stat().st_size > 0

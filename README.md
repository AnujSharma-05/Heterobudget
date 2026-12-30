# HeteroBudget

HeteroBudget is a research-code project testing whether weight-tied residual graph convolution can reduce trainable parameters while retaining node-classification performance on heterophilic graphs. Weight tying is established prior work; this project makes no novelty or state-of-the-art claim.

## Research question

Can weight-tied residual message passing improve the parameter-efficiency trade-off of node-classification GNNs under heterophily?

## Current results — partial

Only six of 970 planned run records have completed (all on official split 0, seed 1). These single-run values are exploratory; `+/- 0` means one observation, not zero uncertainty.

| Dataset | Model | Task metric | Layers | Width | Parameters | Runs | Mean test metric +/- std. dev. |
|---|---|---|---:|---:|---:|---:|---:|
| Amazon-Ratings | GCN | Accuracy | 4 | 64 | 27,909 | 1 | 0.4604 +/- 0.0000 |
| Amazon-Ratings | MLP | Accuracy | 4 | 64 | 27,909 | 1 | 0.4359 +/- 0.0000 |
| Roman-Empire | GCN | Accuracy | 4 | 64 | 28,754 | 1 | 0.3653 +/- 0.0000 |
| Roman-Empire | MLP | Accuracy | 4 | 64 | 28,754 | 1 | 0.6615 +/- 0.0000 |
| Roman-Empire | Untied residual GCN | Accuracy | 4 | 64 | 37,074 | 1 | 0.8034 +/- 0.0000 |
| Roman-Empire | Weight-tied residual GCN | Accuracy | 4 | 64 | 24,594 | 1 | 0.7963 +/- 0.0000 |

![Partial test metric versus trainable parameter count](results/figures/test_metric_vs_parameters.png)

## Reproduction

```powershell
python -m heterobudget.cli experiment --config configs/experiments/baseline.yaml
python -m heterobudget.cli experiment --config configs/experiments/parameter_budget.yaml
python -m heterobudget.cli experiment --config configs/experiments/ablations.yaml
python -m heterobudget.cli experiment --config configs/experiments/extended.yaml
python -m heterobudget.cli experiment --config configs/experiments/extra_models.yaml
python -m heterobudget.evaluation.reporting --input results/raw/phase3/runs.jsonl --expected-runs 970
```

## Limitations

- The 970-run plan projects to roughly 100 CPU hours from one measured full run; the available sweep stopped after six successes and zero logged failures.
- All recorded results use only split 0 and seed 1. Parameter-matched training comparisons, ablations, Tolokers/Questions, and extra seeds/GraphSAGE remain unrun.
- Do not infer generalization or model rankings from these single-split observations. No performance conclusion is claimed.

## Current status

- Implemented: validated PyG dataset loading, MLP/GCN/GraphSAGE and tied/untied residual GCNs, validation-based tuning and early stopping, strict merged YAML configuration, integer-width parameter matching, ablations, resumable JSONL runs, and traceback logging.
- Verified locally: all five heterophily datasets load with their official masks; the test suite and CLI pass; a short CPU training smoke test runs.
- Partially run: six of 970 planned records; the results table and plot above were generated from raw JSONL records only.
- Pending: remaining official splits, parameter-matched training, ablations, extended datasets, additional seeds and GraphSAGE, followed by a complete analysis.
- No benchmark conclusion is claimed until it is supported by completed raw runs. `residual_gcn` is an alias for the tied residual GCN, not the untied model; tied and untied models are distinct comparisons.

## Setup

```powershell
python -m venv .venv
& .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Quick start

```powershell
python -m heterobudget.cli inspect --dataset Roman-Empire
python -m heterobudget.cli train --dataset Roman-Empire --model weight_tied_resgcn --split 0 --seed 1 --epochs 5
python -m heterobudget.cli experiment --config configs/experiments/baseline.yaml
python -m pytest -q
```

Dataset names supported by the loader: `Roman-Empire`, `Amazon-Ratings`, `Minesweeper`, `Tolokers`, and `Questions` (plus optional `Cora`). Only Roman-Empire has been verified end to end so far.

Supported CLI model keys: `mlp`, `gcn`, `residual_gcn`, `graphsage`, `untied_resgcn`, and `weight_tied_resgcn`. The tied and untied variants use the same width/depth and differ in whether propagation weights are reused.

Experiment configs are strict overrides of `configs/default.yaml`; unknown keys are rejected. Each configured tuning trial is fit and selected using validation metrics only, after which the selected checkpoint is evaluated on the test mask once. Successful runs and trial records are resumable from JSONL files; failures include tracebacks. See [the experiment report](docs/REPORT.md) for methods, partial findings, and limitations.

The main datasets use PyG-provided masks. Accuracy is the primary metric for Roman-Empire and Amazon-Ratings; ROC-AUC is primary for Minesweeper, Tolokers, and Questions. Experiment runs append raw records to `results/raw/runs.jsonl` and `results/raw/trials.jsonl`, with checkpoints under `results/checkpoints/`; downloaded datasets and raw outputs are excluded from version control.

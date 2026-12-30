# HeteroBudget

HeteroBudget is a research-code project testing whether weight-tied residual graph convolution can reduce trainable parameters while retaining node-classification performance on heterophilic graphs. Weight tying is established prior work; this project makes no novelty or state-of-the-art claim.

## Research question

Can weight-tied residual message passing improve the parameter-efficiency trade-off of node-classification GNNs under heterophily?

## Preliminary: one split, one seed

The raw log contains 12 successful baseline records (split 0, seed 1) across Roman-Empire, Amazon-Ratings, and Minesweeper, with no failed records. The table reports actual trainable parameter counts and aggregates only successful raw records. Each row has one run, so its standard deviation is 0.0000; that is not an estimate of variability.

| Dataset | Model | Test metric | Layers | Width | Trainable parameters | Runs | Mean ± std. dev. |
|---|---|---|---:|---:|---:|---:|---:|
| Amazon-Ratings | GCN | Accuracy | 4 | 64 | 27,909 | 1 | 0.4604 ± 0.0000 |
| Amazon-Ratings | MLP | Accuracy | 4 | 64 | 27,909 | 1 | 0.4359 ± 0.0000 |
| Amazon-Ratings | Untied residual GCN | Accuracy | 4 | 64 | 36,229 | 1 | 0.4993 ± 0.0000 |
| Amazon-Ratings | Weight-tied residual GCN | Accuracy | 4 | 64 | 23,749 | 1 | 0.4839 ± 0.0000 |
| Minesweeper | GCN | ROC-AUC | 4 | 64 | 8,962 | 1 | 0.6869 ± 0.0000 |
| Minesweeper | MLP | ROC-AUC | 4 | 64 | 8,962 | 1 | 0.4959 ± 0.0000 |
| Minesweeper | Untied residual GCN | ROC-AUC | 4 | 64 | 17,282 | 1 | 0.9073 ± 0.0000 |
| Minesweeper | Weight-tied residual GCN | ROC-AUC | 4 | 64 | 4,802 | 1 | 0.9063 ± 0.0000 |
| Roman-Empire | GCN | Accuracy | 4 | 64 | 28,754 | 1 | 0.3653 ± 0.0000 |
| Roman-Empire | MLP | Accuracy | 4 | 64 | 28,754 | 1 | 0.6615 ± 0.0000 |
| Roman-Empire | Untied residual GCN | Accuracy | 4 | 64 | 37,074 | 1 | 0.8034 ± 0.0000 |
| Roman-Empire | Weight-tied residual GCN | Accuracy | 4 | 64 | 24,594 | 1 | 0.7963 ± 0.0000 |

![Preliminary: one split, one seed — test metric versus trainable parameter count](results/figures/test_metric_vs_parameters.png)

## Reproduce

```powershell
python -m pip install -r requirements.txt
python -m heterobudget.cli experiment --config configs/experiments/baseline_split0.yaml
.\scripts\run_baseline.ps1
python -m heterobudget.evaluation.reporting --input results/raw/phase3/runs.jsonl --expected-runs 970
python -m pytest -q
```

`baseline_split0.yaml` runs the 12 dataset/model combinations for this exact split and seed from an empty result log. `run_baseline.ps1` targets the six originally missing jobs and is safe to restart. Raw results and checkpoints are excluded from version control, so retain the local JSONL logs to reproduce the aggregate exactly.

## Limitations

- This is **preliminary: one split, one seed**: 12 of 970 planned run records, all on split 0 and seed 1. A single-run standard deviation of zero does not measure uncertainty.
- Remaining official splits, parameter-matched training, ablations, Tolokers and Questions baselines, extra seeds, and GraphSAGE remain unrun.
- These observations do not establish generalization or a reliable model ranking. Test metrics were evaluated only after validation-based selection and were not used for tuning.

## Current status

- Implemented: validated PyG dataset loading, MLP/GCN/GraphSAGE and tied/untied residual GCNs, validation-based tuning and early stopping, strict merged YAML configuration, integer-width parameter matching, ablations, resumable JSONL runs, and traceback logging.
- Verified locally: all five heterophily datasets load with their official masks; the test suite and CLI pass; CPU training smoke tests run.
- Partially run: 12 of 970 planned records; the table and plot above were regenerated from raw JSONL records only.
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

Dataset names supported by the loader: `Roman-Empire`, `Amazon-Ratings`, `Minesweeper`, `Tolokers`, and `Questions` (plus optional `Cora`). Baseline training has run on the first three; the other two have been loaded and validated but not included in this partial sweep.

Supported CLI model keys: `mlp`, `gcn`, `residual_gcn`, `graphsage`, `untied_resgcn`, and `weight_tied_resgcn`. The tied and untied variants use the same width/depth and differ in whether propagation weights are reused.

Experiment configs are strict overrides of `configs/default.yaml`; unknown keys are rejected. Each configured tuning trial is fit and selected using validation metrics only, after which the selected checkpoint is evaluated on the test mask once. Successful runs and trial records are resumable from JSONL files; failures include tracebacks. See [the experiment report](docs/REPORT.md) for methods, partial findings, and limitations.

The main datasets use PyG-provided masks. Accuracy is the primary metric for Roman-Empire and Amazon-Ratings; ROC-AUC is primary for Minesweeper, Tolokers, and Questions. Experiment runs append raw records to `results/raw/phase3/runs.jsonl` and `results/raw/phase3/trials.jsonl`, with checkpoints under `results/checkpoints/`; downloaded datasets and raw outputs are excluded from version control.

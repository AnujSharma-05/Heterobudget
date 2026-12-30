# HeteroBudget

HeteroBudget is a research-code project testing whether weight-tied residual graph convolution can reduce trainable parameters while retaining node-classification performance on heterophilic graphs. Weight tying is established prior work; this project makes no novelty or state-of-the-art claim.

## Current status

- Implemented: validated PyG dataset loading, MLP/GCN/GraphSAGE and tied/untied residual GCNs, validation-based tuning and early stopping, strict merged YAML configuration, integer-width parameter matching, ablations, resumable JSONL runs, and traceback logging.
- Verified locally: all five heterophily datasets load with their official masks; the test suite and CLI pass; a short CPU training smoke test runs.
- Pending: the requested controlled baseline, parameter-matched, ablation, extended-dataset, and multi-seed benchmark runs, followed by result aggregation and analysis.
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

Experiment configs are strict overrides of `configs/default.yaml`; unknown keys are rejected. Each configured tuning trial is fit and selected using validation metrics only, after which the selected checkpoint is evaluated on the test mask once. Successful runs and trial records are resumable from JSONL files; failures include tracebacks.

The main datasets use PyG-provided masks. Accuracy is the primary metric for Roman-Empire and Amazon-Ratings; ROC-AUC is primary for Minesweeper, Tolokers, and Questions. Experiment runs append raw records to `results/raw/runs.jsonl` and `results/raw/trials.jsonl`, with checkpoints under `results/checkpoints/`; downloaded datasets and raw outputs are excluded from version control.

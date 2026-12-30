# HeteroBudget

HeteroBudget is a research-code project testing whether weight-tied residual graph convolution can reduce trainable parameters while retaining node-classification performance on heterophilic graphs. Weight tying is established prior work; this project makes no novelty or state-of-the-art claim.

## Current status

- Implemented: PyG dataset loading and official-mask validation; MLP, GCN, GraphSAGE, residual, tied, and untied models; training with validation-based early stopping; metrics and JSONL run records.
- Verified locally: Roman-Empire inspection, model/data/metric unit tests, and short CPU smoke runs.
- Not yet established: successful loading of all five datasets in this environment, full baseline comparisons, parameter-matched sweeps, ablations, multi-split/seed results, and final analysis.
- The smoke runs are pipeline checks, not benchmark evidence. No performance conclusion is claimed.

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
python -m pytest -q
```

Dataset names supported by the loader: `Roman-Empire`, `Amazon-Ratings`, `Minesweeper`, `Tolokers`, and `Questions` (plus optional `Cora`). Only Roman-Empire has been verified end to end so far.

Supported CLI model keys: `mlp`, `gcn`, `residual_gcn`, `graphsage`, `untied_resgcn`, and `weight_tied_resgcn`. The tied and untied variants use the same width/depth and differ in whether propagation weights are reused.

The main datasets use PyG-provided masks. Accuracy is the primary metric for Roman-Empire and Amazon-Ratings; ROC-AUC is primary for Minesweeper, Tolokers, and Questions. Training runs append records to `results/raw/runs.jsonl`; downloaded datasets and raw logs are kept out of version control.
